// Copyright © 2026 Eigen Labs.
//
// The front of a wide mixer at 104 and 128 rows: norm, down projection (8192 -> 256, 8-bit) and the rows pass of the up projection, in
// three launches with the engine's bits:
//
//   norm    the mixer's norm launch, which also makes the rows pass of the down product from the values it has in registers
//   product 16x32 tiles on the matrix units, their 8192 columns split over sixteen threadgroups; beside it the four injection columns
//   close   one threadgroup a row: adds the pieces, forms the open outputs again in the engine's order from one list, applies the
//           activation and makes the rows pass of the up projection (`Qwen4ExpAccelQ8.lateRowsLaunch`'s outputs)
//
// One product over all 8192 columns is a long wait for few threadgroups. Sixteen pieces of 512 columns fill the GPU, and a piece holds
// groups of 64 columns of one node of the engine's closing tree only (group g belongs to node g % 4).
//
// The allowance, in units of 2^-24 of the sizes named. S is the engine's FP32 sum, V the one here, E the exact one; d >= |S - E| + |V - E|.
//   S: as in `Qwen4ExpAccelQ8.rowsSource` for K = 8192, 32 steps a lane. For each octet of columns the prefixes that can round, the two
//      roundings of scale * p + bias * t, the additions into its lane and two levels of the tree, |x| |w| each (Cauchy, by octet and then by
//      group); the levels three to five of the tree, |t| of each group (three of the five |t|).
//   V: what the matrix unit's sum of a group can lose (at most one spacing for each input off the grid, twice), |t| for the group's own
//      rounding, and after every addition the size of the sum it gave: in the pieces, where pieces of a node are added, and at the two
//      levels of the tree. A rounding to nearest is at most 2^-24 of its result, so this holds however the groups are dealt out.
//   One |t| is left over, and one |V|, which takes the rounding of V - d and V + d. The factor 1 + 2^-6 covers the rounding of d itself.
// An output is settled if V - d and V + d are the same bf16 number: rounding never falls as its argument rises, so S gives that number too.
// Measured, not proved: that the matrix units add a group's 64 products with FP32 roundings (`Qwen4ExpAccelQ8.checkSingle` on whole
// numbers, for this very tile), and where they place their results (`probe`).
//
// The above is submission db779ead (#932), form `pieces` below. Form `runs` keeps its norm, injection and closing loop and makes the product
// another way: the 32 steps of a node in two runs, two products of 32 columns a group, four tiles of 16 rows a threadgroup. Its allowance D
// takes three factors for each group, row times column on the matrix units beside the product, and one size for four outputs. In units of 2^-24:
//   |w|, the norm of its 64 weights, times
//     S  for each octet its terms of the lane sums, its own rounding and two levels of the tree: |x| of the octet times 35 - max(step, 1)
//     V  s d1 goes into the running sum on its own: |x| of the first 32 columns
//   |s|, times
//     S  255 times each prefix of an octet's |x| that can round (the larger of its positive and its negative part)
//     V  what the two products can lose: a rounding at spacing v uses up an input that is no multiple of v and loses v / 2 at most
//   max(|b|, |b + 128 s|), times
//     S  |t| of each octet, and its prefixes that can round
//     V  the rounding of b + 128 s and of its product, 2 |sum x|; that part of s d1, |sum x| of the first 32 columns; and the roundings
//        of sum x itself where its 64 values do not fit 24 bits
//   and the sizes of the sums formed: 3 times the running sum after every group (the largest of four neighbouring outputs), each sum that joins
//   the runs, each node once, the next level twice and the output three times, for S, for V and for the rounding of V - D and V + D.
// The factors are rounded up to bf16 and D is raised by 2^-6. Rows with a value outside 2^-93 ... 2^60 other than 0 have infinite factors.
// `Detail.wideBounds` takes one factor of each kind for 256 columns, a SIMD group of the norm, where the above has four: a tenth of the
// norm's arithmetic for them is gone with a third of the time, against 1 to 3 more open outputs a row. None is smaller than what it stands for:
//   |w|   the root of the squares' sum over all 256 columns, on both sides (Cauchy once more), and the last term counted as one more size
//   |s|   7 times the octet's sum of sizes, if that rounds with its smallest value's exponent for a unit: the unit is then no larger and the
//         sum no smaller than for any prefix. A column counts twice as soon as it is small enough for the lowest unit its bits can have.
//   |b|   the same with the larger column factor of the four groups; |t| of the octets of a group is no less than |sum x| of its half.
// The load check compares it with the factors above on every mixer and input (`Plan.covered`), and has to notice the form without an allowance.
// Measured, not proved, as above: the units' FP32 roundings and places; `Plan.placed` runs the serving product on whole numbers. Half a
// spacing a loss needs roundings to nearest: `Qwen4ExpAccelQ8.nearest32` measures them at load, and without them form `pieces` is left.
//
// `DARKBLOOM_QWEN4_HC_FRONT_SPLIT=0` turns it off, `=force` serves it after its checks whatever its time. Load log: `[qwen4-hc-front]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The order of launches that do not read each other, in the rounds of 104 and 128 rows. No bits depend on it. 0: as built before.
enum Qwen4ExpLaunchOrder {
	private static func read(_ name: String, _ standard: Int) -> Int {
		Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_ORDER_" + name].flatMap { Int($0) } ?? standard
	}
	/// `DARKBLOOM_QWEN4_ORDER_ROUTER=1...3`: what the routed front needs of `x` alone runs beside the router, not beside the route.
	/// 2 inside one load against 0: 0.072 +- 0.025 ms less with 24 and 104 rows, no change at 128; 1 loses.
	/// 0: `DARKBLOOM_QWEN4_FRONT_ROWS_BESIDE_ROUTER` (a120fdd5) serves the same order and more. Read only with that switch off.
	static let router = read("ROUTER", 0)
	/// `DARKBLOOM_QWEN4_ORDER_INJECT=1, 2`: the mixer's injection beside its product, not beside its closing.
	/// Both lose: 0.11 to 0.18 ms.
	static let inject = read("INJECT", 0)
	/// `DARKBLOOM_QWEN4_ORDER_SHARED_DOWN=1`: the shared expert's down projection ahead of the routed experts'.
	/// Inside one load: 0.165 +- 0.018 ms less with 24 and 104 rows, 0.201 +- 0.027 at 128.
	static let sharedDown = read("SHARED_DOWN", 1)
	/// `DARKBLOOM_QWEN4_ORDER_KEYS=1`: the attention's keys ahead of its query.
	static let keys = read("KEYS", 0)
}

enum Qwen4ExpHCFront {
	typealias Launch = MLXFast.MLXFastKernel.Launch
	typealias Bank = Qwen4ExpWideWindow.MatrixBank

	private static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_FRONT_SPLIT"] ?? "")
		.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	static let enabled = !["0", "false", "off", "no"].contains(mode) && Qwen4ExpAccelUp.singleEnabled
	static let forced = mode == "force"
	static let widths: Set<Int> = [104, 128]

	/// How the product is cut and its allowance made (above). `DARKBLOOM_QWEN4_HC_FRONT_RUNS=0` leaves the first alone, as in #932.
	enum Form: CaseIterable {
		case pieces, runs
		var enabled: Bool { self == .pieces || Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_RUNS") }
		var name: String { self == .pieces ? "\(Qwen4ExpHCFront.pieces) pieces" : "\(Qwen4ExpHCFront.runs) runs" }
	}

	/// Forms of one launch that take the place of the winner's once every mixer gives the same bits with them, without a race: measured by
	/// alternating requests. From `133958f7` (akki).
	enum Detail: String, CaseIterable {
		/// The two SIMD groups that make a row's activations fill a half of the list of open outputs each, without waiting for the other's
		/// count; six groups instead of eight close a row at 104 rows. `DARKBLOOM_QWEN4_HC_CLOSE_HALVES=0`: no.
		case halves
		/// Each SIMD group uses a column of injection weights on four consecutive tokens.
		/// The four accumulators retain their original lane order and reduction tree.
		case injectFour
		/// Spread the open down outputs over twelve SIMD groups per row, at 104 rows. At 128 rows a row has eight, and twelve save nothing.
		case closeTwelve
		/// Form `runs` with the paired norm: the allowance's factors by 256 columns, not 64, and the octets' sums formed in the closing, where a
		/// few of them are read, not written by the norm. From submission 9205c16e-1ec7-4b6f-a90b-f0d4d4ef6936 (Meganpark980320), in this form from
		/// 7427d922-1402-4e12-9fdc-936f59fb3e10 (patternrecognition9-del). `DARKBLOOM_QWEN4_HC_FRONT_WIDE_BOUNDS=0`: no.
		case wideBounds
		var enabled: Bool { Detail.on.contains(self) }
		private static let on = Set([
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_CLOSE_HALVES") ? Detail.halves : nil,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_INJECT_FOUR") && Qwen4ExpHCFront.splitInject ? Detail.injectFour : nil,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_CLOSE_TWELVE") ? Detail.closeTwelve : nil,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_WIDE_BOUNDS") ? Detail.wideBounds : nil,
		].compactMap { $0 })
	}

	private static let k = 8192, n = 256, groups = 128
	private static let tile = (rows: 16, columns: 32), pieces = 16
	/// Multi-SG lockstep tile groups (TM row-tiles x TN col-tiles of 16x32 per threadgroup) to share L1 weight/activation loads.
	/// `DARKBLOOM_QWEN4_HC_FRONT_SHARED_TILES=0` keeps the original single-SG 16x32 tile alone.
	struct TileGroup: Hashable {
		let tm: Int, tn: Int
		var sgs: Int { tm * tn }
		var label: String { "\(tile.rows * tm)x\(tile.columns * tn)s\(sgs)" }
	}
	static let sharedTilesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_SHARED_TILES")
	static var candidateGroups: [TileGroup] {
		sharedTilesEnabled
			? [TileGroup(tm: 1, tn: 1), TileGroup(tm: 2, tn: 1), TileGroup(tm: 4, tn: 1), TileGroup(tm: 2, tn: 2), TileGroup(tm: 4, tn: 2)]
			: [TileGroup(tm: 1, tn: 1)]
	}
	/// The groups of form `runs`: four tiles below each other, and from `82ec2509` (Mahmoud) 2 x 2 tiles, from `32cabb39` 4 x 2 and 2 x 4
	/// (`DARKBLOOM_QWEN4_HC_FRONT_2D=0`: the first alone).
	private static let runsGroup = TileGroup(tm: 4, tn: 1)
	static let runsGroups: [TileGroup] =
		[runsGroup] + (Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_2D")
			? [TileGroup(tm: 2, tn: 2), TileGroup(tm: 4, tn: 2), TileGroup(tm: 2, tn: 4)] : [])
	/// At 128 rows this form serves once it passed the checks, whatever the short race says: it was the fastest in every load that ran undisturbed.
	/// `DARKBLOOM_QWEN4_HC_FRONT_PIN_128=0`: the fastest of the race, as at the other widths.
	static func pinned(_ w: Int, among plans: [Plan]) -> Int? {
		guard w == 128, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_PIN_128") else { return nil }
		return plans.firstIndex { $0.form == .runs && $0.pairedNorm && $0.group == TileGroup(tm: 2, tn: 2) }
	}
	/// The widths of `closeTwelve`. `DARKBLOOM_QWEN4_HC_CLOSE_TWELVE_128=0`: not at 128 rows.
	private static let twelveAt: Set<Int> = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_CLOSE_TWELVE_128") ? [104, 128] : [104]
	/// `wideBounds` at 104 rows too, with `columnTiles` and `shortTurns`. The last tile there has eight places without a row. From `cb73d714-09bb-44fd-a247-c022137e1db1` (patternrecognition9-del).
	/// `22a7fb05-c068-4e1b-87d1-9fca05d728cd` (bellum19) has the same switch, off.
	/// `DARKBLOOM_QWEN4_HC_FRONT_WIDE_BOUNDS_104=0`: at 128 rows alone.
	private static let wideBounds104 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_WIDE_BOUNDS_104")
	/// Four SIMD groups a row for the injection, one a stream, from `305d5c6b` (dadon) by way of `32cabb39`.
	/// `DARKBLOOM_QWEN4_HC_FRONT_SPLIT_INJECT=0`: one for all four.
	private static let splitInject = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_SPLIT_INJECT")
	/// Four factors a group: the norm of w, a zero (the product takes whole sixteens), |b| and |b + 128 s|.
	private static let factors = 4 * groups
	/// From `fe3935ed` (akki-rock05): form `pieces` loads two groups at a time at 104 rows (`DARKBLOOM_QWEN4_HC_FRONT_PAIR_STEPS=0`: one), and
	/// four SIMD groups close a row at 128 (`DARKBLOOM_QWEN4_HC_FRONT_CLOSE_FOUR=0`: eight). Form `runs` takes eight at both widths, which is
	/// 1.3 us a mixer faster there.
	private static let pairSteps = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_PAIR_STEPS")
	private static let closeFour = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_CLOSE_FOUR")
	/// From `aae7e4d9` (spariev): the norm of form `runs` with one owner for every octet of the bound. 256 threads do two of the old norm's groups
	/// each; with 512, both lanes of a pair build the same octet. It races with every tile group of the form.
	/// `DARKBLOOM_QWEN4_HC_RUNS_PAIRED_NORM=0` leaves it out.
	static let pairedNorm = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_RUNS_PAIRED_NORM")
	/// Form `runs`: runs of a node's steps, factors a group.
	private static let runs = 2, sets = 3
	/// `Detail.wideBounds`: factors a row or an output, three for each 256 columns.
	private static let wideFactors = 3 * k / 256

	static func say(_ text: String) {
		FileHandle.standardError.write(Data("[qwen4-hc-front] \(k)x\(n) \(text)\n".utf8))
	}

	/// The closing reads scale and bias of an open output's next four steps together: 16 bytes at once, eight times a lane and output, where it read two
	/// bytes 64 times. The scale lies there times 2^24, which every scale in use bears exactly, so a product an octet falls away. The same sums in the
	/// same order. From submission b1f17b9b-4e6a-4582-8172-04a7bef5a1ad (akki-rock05), here on the closing that forms its octets' sums itself. A table of
	/// 128 KiB a mixer. Serves after the check of the closings on every mixer. `DARKBLOOM_QWEN4_HC_CLOSE_PAIRS=0`: two reads a step.
	private static let closePairs = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_CLOSE_PAIRS")
	/// bf16 [N, steps / 4, 4 nodes, 4 steps, 2]: scale times 2^24, bias.
	private static func rates(_ scales: MLXArray, _ biases: MLXArray) -> MLXArray {
		let raised: MLXArray = (scales.asType(.float32) * Float(0x1p24)).asType(.bfloat16)
		let both: MLXArray = stacked([raised, biases], axis: -1).reshaped([n, groups / 16, 4, 4, 2])
		return contiguous(both.transposed(0, 1, 3, 2, 4))
	}

	// MARK: Tables

	struct Tables {
		fileprivate struct Entry { let source: [MLXArray], table: [MLXArray], rates: MLXArray? }  // the source is held, so that its key stays its own
		fileprivate let entries: [Bank.Key: Entry]
		fileprivate let gains: DType  // of the norms' weights
		let form: Form  // read by the race in Qwen4ExpHCFused.swift

		/// Codes less 128, scales and biases, column factors for each mixer: 2.4 MiB. nil when a mixer is outside the checked range.
		static func make(_ mixers: [Qwen4ExpGatedResidual], _ form: Form) -> Tables? {
			guard enabled, form.enabled, let first = mixers.first, Device.defaultDevice().deviceType == .gpu else { return nil }
			let gains = first.hcNorm.weight.dtype
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
			guard Memory.activeMemory + (mixers.count + 4) * n * (k + 4 * groups + 2 * factors) <= cap / 10 * 8 else { say("\(form.name): no room"); return nil }
			guard Qwen4ExpAccelQ8.checkSingle(tile.rows, tile.columns, 1) else { say("the product did not pass its check"); return nil }
			guard form == .pieces || Qwen4ExpAccelQ8.nearest32 else { say("\(form.name): the matrix units do not round to nearest"); return nil }
			return try? withError { fault -> Tables? in
				// At most 256, and not so small that a square vanishes in `columns`.
				func within(_ a: MLXArray) -> MLXArray {
					let size: MLXArray = abs(a.asType(.float32))
					return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
				}
				var entries = [Bank.Key: Entry]()
				for m in mixers {
					guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases, q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
						q.weight.shape == [n, k / 4], q.weight.dtype == .uint32, q.scales.shape == [n, groups], b.shape == q.scales.shape,
						q.scales.dtype == .bfloat16, b.dtype == .bfloat16, m.hcNorm.weight.dtype == gains, m.hcNorm.weight.size == k,
						let key = Bank.key(q.weight, q.scales, b)
					else { say("a mixer has another shape"); return nil }
					var table = (form == .pieces ? columns : runsColumns)(
						[q.weight, q.scales, b], template: [("K", k), ("LIM", form == .pieces ? factors : sets * groups)], grid: (groups, n, 1),
						threadGroup: (groups, 1, 1), outputShapes: [[n, k], [n / 32, groups, 64], [n, form == .pieces ? factors : sets * groups]],
						outputDTypes: [.int8, .bfloat16, .bfloat16])
					let inside = [within(q.scales), within(b)]
					guard table.count == 3 else { return nil }
					if form == .runs, Detail.wideBounds.enabled {
						table += wideColumns(
							[q.weight, q.scales, b], template: [("K", k)], grid: (k / 256, n, 1), threadGroup: (k / 256, 1, 1),
							outputShapes: [[n, wideFactors]], outputDTypes: [.bfloat16])
					}
					let together: MLXArray? = form == .runs && closePairs && closeSums ? rates(q.scales, b) : nil
					try checkedEval(table + inside + (together.map { [$0] } ?? []))
					try fault.check()
					guard inside.allSatisfy({ $0.item(Bool.self) }) else { say("a mixer is outside the checked range"); return nil }
					entries[key] = Entry(source: [q.weight, q.scales, b], table: table, rates: together)
				}
				return Tables(entries: entries, gains: gains, form: form)
			}
		}
	}

	// MARK: One width

	/// The code of a mixer's product, closing and up projection, each brought in beside the launch ahead of it, as `Qwen4ExpSettledQ8` does it for its own.
	/// From `cb73d714-09bb-44fd-a247-c022137e1db1` (patternrecognition9-del), the texts after `b2c625f2-7236-4dca-9838-f3dd74cd4098` (Meganpark980320).
	/// A few threadgroups of the pipeline that serves, on constant arrays and the weights; they store nothing; their outputs have one element, so that a buffer is bound. At 128 rows.
	/// `DARKBLOOM_QWEN4_WARM_MIXERS=0`: none. The layer of `CBv2PromptLead` goes without.
	struct Warm: @unchecked Sendable {
		static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WARM_MIXERS")
		static let groups = 20
		fileprivate var product: Launch?
		fileprivate var again: Launch?  // of `Plan.again`'s product
		fileprivate let close: Qwen4ExpSpread.Twin
		fileprivate let hyper: MLXArray  // the normed streams
		fileprivate let made: [MLXArray]  // group sums and row factors
		fileprivate let parts: [MLXArray]  // sums, sizes and bounds with two open outputs a row
		fileprivate let sums: MLXArray  // in the place of a round's array
		fileprivate let up: [MLXArray]  // rest, group sums, row factors, the injection's columns

		/// The constant arrays `still`, for a launch to be encoded behind those that make `made` and `others`.
		static func behind(_ made: MLXArray, and others: [MLXArray] = [], _ still: [MLXArray]) -> [MLXArray] {
			// `depends` runs on the stream of its first input's maker.
			Array(depends(inputs: [made] + still, dependencies: [made] + others).dropFirst())
		}
	}

	struct Plan {
		let width: Int
		fileprivate(set) var group: TileGroup
		fileprivate let norm: Launch, plain: Launch  // with and without a pending branch
		fileprivate var product: Launch
		fileprivate let probe: Launch?, inject: Launch
		fileprivate var close: Qwen4ExpSpread.Twin
		fileprivate let tables: Tables
		fileprivate let pairedNorm: Bool, details: Set<Detail>
		fileprivate let before: (norm: Launch, product: Launch)?  // `Detail.wideBounds`: the launches with the narrow factors, for the load check
		fileprivate let joined: Bool  // `joinedRuns`
		fileprivate var apart = [Plan]()  // `joinedRuns`: the plan with the runs apart, for the load check
		/// Norm and product with their large outputs in arrays they are given (`Qwen4ExpRoundArrays`).
		fileprivate var again: (norm: Launch, product: Launch)?
		fileprivate var near = false  // `shortTurns`
		fileprivate var fixed = false  // `fixedCloses`
		fileprivate var pairs = false  // `pairedReads`: the closings take `Tables.Entry.rates` behind their other inputs
		fileprivate var ordered = false  // `ordered`
		fileprivate var within = false  // `within`
		/// The norm that leaves its residual out, and the one behind it, which forms two (`Qwen4ExpLateResidual`); each also with its large outputs in
		/// arrays it is given (`Qwen4ExpRoundArrays`).
		fileprivate typealias Late = (own: Launch, again: Launch?)
		fileprivate var late: (leaves: Late, second: Late)?
		var leavesResidual: Bool { late != nil }
		fileprivate var warm: Warm?  // `warmed`
		fileprivate var wide: Bool { before != nil }

		/// Codes, scales with biases, and the column factors this plan reads.
		private func served(_ table: [MLXArray]) -> [MLXArray]? {
			guard wide else { return Array(table.prefix(3)) }
			return table.count == 4 ? [table[0], table[1], table[3]] : nil
		}
		var form: Form { tables.form }
		/// The forms of `Qwen4ExpSpread` that this plan holds.
		var spread: [Qwen4ExpSpread.Form] { close.forms }

		/// The same plan with one more of the forms below, nil where it has no place.
		func refined(_ detail: Detail) -> Plan? {
			guard detail.enabled, detail != .closeTwelve || (form == .runs && twelveAt.contains(width)) else { return nil }
			guard detail != .wideBounds || (form == .runs && pairedNorm && (width == 128 || width == 104 && Qwen4ExpHCFront.wideBounds104)) else { return nil }
			return makePlan(rows: width, tables: tables, group: group, pairedNorm: pairedNorm, details: details.union([detail]))
		}
		/// Load only: this plan with next to no allowance in the closing, which the comparison with the present launches has to notice.
		func blinded() -> Plan? {
			makePlan(rows: width, tables: tables, group: group, pairedNorm: pairedNorm, details: details, blind: true, joined: joined)
		}
		var label: String {
			form == .pieces ? "\(group.label) in \(form.name)"
				: form.name + (group == runsGroup ? "" : " in \(group.label)") + (pairedNorm ? ", paired norm" : "")
		}

		/// `a`: hyper, branch, inject, gains, eps, inv, as the mixers' norm launch takes them. `down`, `injection`: weight, scales, biases.
		/// Of `combined` [1, W, 260] the injection's four columns alone are written. `rows`: as `Qwen4ExpAccelQ8.lateRowsLaunch` gives them.
		/// `round`: the arrays of the round and the one for this mixer's stream.
		/// `first`: branch and gates that go into `hyper` before the pending ones. `leaves`: the residual is not written, `hidden` is `hyper` then.
		func callAsFunction(
			_ a: [MLXArray], residual: Bool, down: [MLXArray], injection: [MLXArray], round: (arrays: Qwen4ExpRoundArrays, stream: Qwen4ExpRoundArrays.Slot)? = nil,
			first: [MLXArray] = [], leaves: Bool = false
		)
			-> (hidden: MLXArray, normed: MLXArray, combined: MLXArray, rows: [MLXArray])?
		{
			guard a.count == 6, a[0].shape == [1, width, k], a[0].dtype == .bfloat16, a[3].dtype == tables.gains, a[3].size == k,
				down.count == 3, injection.count == 3, let key = Bank.key(down[0], down[1], down[2]), let entry = tables.entries[key],
				let t = served(entry.table)
			else { return nil }
			let rates: [MLXArray] = pairs ? [entry.rates].compactMap { $0 } : []
			let kept = residual ? round : nil
			let x: [MLXArray]  // hidden, normed, group sums and losses, row factors, octet sums (not with wide factors)
			if leaves || !first.isEmpty {
				guard residual, let late, first.isEmpty || (first.count == 2 && !leaves) else { return nil }
				let turn: Late = leaves ? late.leaves : late.second, given: [MLXArray] = [a[0]] + first + Array(a[1...])
				var slots: [Qwen4ExpRoundArrays.Slot] = wide ? [.normed] : [.normed, .octets], places: [Int] = wide ? [0] : [0, 3]
				let y: [MLXArray]
				if let kept, let own = turn.again {
					if !leaves { (slots, places) = ([kept.stream] + slots, [0] + places.map { $0 + 1 }) }
					y = kept.arrays.write(slots, at: places, given, first: turn.own, again: own)
				} else { y = turn.own(given) }
				x = leaves ? [a[0]] + y : y
			} else if let kept, let again {
				x = kept.arrays.write([kept.stream, .normed] + (wide ? [] : [.octets]), at: [0, 1] + (wide ? [] : [4]), a, first: norm, again: again.norm)
			} else {
				x = (residual ? norm : plain)(a)
			}
			guard x.count == (wide ? 4 : 5) else { return nil }
			// `Qwen4ExpLaunchOrder.inject`: the injection's launch. 0: beside the closing; 1: beside the product, behind it; 2: beside the product, before it.
			let order = Qwen4ExpLaunchOrder.inject
			var ahead = order == 2 ? inject([x[1]] + injection) : []
			let i2 = ahead, warm = CBv2PromptLead.building ? nil : self.warm
			// In the round's array the product is another pipeline, which has a launch of a few threadgroups of its own.
			let inRound: Bool = again != nil && kept?.arrays.holds(.sums) == true
			if let warm, let brief = inRound ? warm.again : warm.product {
				ahead += brief(Warm.behind(x[1], [warm.hyper] + warm.made) + t + (inRound ? [warm.sums] : []))
			}
			let factored: [MLXArray] = [ahead.isEmpty ? x[1] : depends(input: x[1], dependencies: ahead), x[2], x[3]] + t
			var p: [MLXArray]
			if let kept, let again {
				p = kept.arrays.write([.sums], at: [0], factored, first: product, again: again.product)
			} else {
				p = product(factored)
			}
			guard !p.isEmpty else { return nil }
			let i = i2.isEmpty ? inject([order == 1 ? depends(input: x[1], dependencies: [p[0]]) : x[1]] + injection) : i2
			guard p.count == (form == .pieces ? 1 : 3), i.count == 1 else { return nil }
			if order == 1 { p = depends(inputs: p, dependencies: i) }
			let octets: [MLXArray] = wide ? [] : [x[4]]
			let codes: MLXArray = form == .pieces ? t[0] : down[0]
			if let warm {
				let still: [MLXArray] = Warm.behind(p[0], [warm.hyper] + warm.parts)
				p = depends(inputs: p, dependencies: warm.close([still[0], codes, down[1], down[2]] + Array(still[1...]) + rates))
			}
			let given: [MLXArray] = [x[1], codes, down[1], down[2]] + p + octets + rates
			let r = close(given)
			guard r.count == 4 else { return nil }
			Qwen4ExpServedLog.note(.hcDown, "matrix units \(label), closed by rows", (k, n, width))
			return (x[0], x[1], i[0], r)
		}

		/// `rows` for the up projection, whose code comes in beside the closing. `combined`: from the launch beside the closing. `up`: a few threadgroups
		/// of the projection on the given rest, group sums, row factors, combined and normed streams.
		func warmed(_ rows: [MLXArray], _ combined: MLXArray, _ up: ([MLXArray]) -> [MLXArray]) -> [MLXArray] {
			guard let warm, !CBv2PromptLead.building, rows.count == 4 else { return rows }
			let brief: [MLXArray] = up(Warm.behind(rows[0], and: [combined], warm.up + [warm.hyper]))
			return brief.isEmpty ? rows : [depends(input: rows[0], dependencies: brief)] + Array(rows[1...])
		}

		/// Load only. Whether each factor for 256 columns pays for the four narrow ones it stands for, by row or output and step, but for the 1 / 64
		/// that rounding them up can make: |w| the root of their squares' sum; |s| and |b| their sum for a row, the largest for an output.
		/// NaN leaves everything open. `wide`: [blocks, places, factors, steps]; `narrow`: [blocks, 4, places, factors, steps]. `unused`: the first places
		/// of the last block that stand for nothing.
		private func factorsCover(_ wide: MLXArray, _ narrow: MLXArray, places: Int, unused: Int = 0, largest: Bool) -> MLXArray {
			let steps = k / 256
			let new: MLXArray = wide.asType(.float32).reshaped([-1, places, sets, steps])
			let old: MLXArray = narrow.asType(.float32).reshaped([-1, 4, places, sets, steps])
			let sizes: MLXArray = old[0..., 0..., 0..., 0 ..< 1, 0...]
			let others: MLXArray = old[0..., 0..., 0..., 1..., 0...]
			let squares: MLXArray = (sizes * sizes).sum(axis: 1)
			let root: MLXArray = squares.sqrt()
			let rest: MLXArray = largest ? others.max(axis: 1) : others.sum(axis: 1)
			let least: MLXArray = concatenated([root, rest], axis: 2) * Float(1 - 0x1p-6)
			let enough: MLXArray = new .>= least
			let open: MLXArray = enough .|| isNaN(new)
			guard unused > 0 else { return open.all() }
			let last = new.dim(0) - 1
			return open[0 ..< last].all() .&& open[last, unused...].all()
		}

		/// Load only. With wide factors: whether each of them covers the narrow ones (`factorsCover`), and whether no output's allowance is below the
		/// narrow factors' one by more than the same 1 / 64. The totals alone would hide most mistakes. nil for a plan without them.
		func covered(_ a: [MLXArray], down: [MLXArray]) -> MLXArray? {
			guard let before, let key = Bank.key(down[0], down[1], down[2]), let table = tables.entries[key]?.table, let t = served(table) else { return nil }
			let x = plain(a), y = before.norm(a)
			guard x.count == 4, y.count == 5 else { return nil }
			let new = product([x[1], x[2], x[3]] + t), old = before.product([y[1], y[2], y[3]] + Array(table.prefix(3)))
			guard new.count == 3, old.count == 3 else { return nil }
			let least: MLXArray = old[2] * Float(1 - 0x1p-6)
			let enough: MLXArray = new[2] .>= least, none: MLXArray = isNaN(new[2])
			let totals: MLXArray = (enough .|| none).all()
			let rows: MLXArray = factorsCover(x[3], y[3], places: tile.rows, unused: (tile.rows - width % tile.rows) % tile.rows, largest: false)
			let columns: MLXArray = factorsCover(t[2], table[2], places: tile.columns, largest: true)
			return stacked([totals, rows, columns]).all()
		}

		/// Load only, for `joinedRuns`: whether the product gives the sums of the runs apart, added, and the same allowance, and sizes no smaller than
		/// the closing would have charged, but for 1 / 64. nil for a plan with the runs apart.
		func joinedAgrees(_ a: [MLXArray], down: [MLXArray]) -> MLXArray? {
			guard let old = apart.first, let key = Bank.key(down[0], down[1], down[2]), let table = tables.entries[key]?.table, let t = served(table) else { return nil }
			let x = plain(a)
			guard x.count == (wide ? 4 : 5) else { return nil }
			let inputs = [x[1], x[2], x[3]] + t
			let new = product(inputs), two = old.product(inputs)
			guard new.count == 3, two.count == 3 else { return nil }
			let runs2: MLXArray = two[0].reshaped([width, 2, 4, n]), sizes2: MLXArray = two[1].reshaped([width, 2, 4, n / 4])
			let sums: MLXArray = (runs2[0..., 0] + runs2[0..., 1]).reshaped([width * 4, n])
			let most: MLXArray = abs(sums).reshaped([width * 4, n / 4, 4]).max(axis: -1)
			let charged: MLXArray = (sizes2[0..., 0] + sizes2[0..., 1]).reshaped([width * 4, n / 4]) + most
			let enough: MLXArray = (new[1] .>= charged * Float(1 - 0x1p-6)) .|| isNaN(new[1])
			let same: MLXArray = arrayEqual(new[0].view(dtype: .uint32), sums.view(dtype: .uint32))
			let bounds: MLXArray = arrayEqual(new[2].view(dtype: .uint32), two[2].view(dtype: .uint32))
			return stacked([enough.all(), same, bounds]).all()
		}

		/// Load only. Whether the product places its sums and the allowance alike, and stores every output once: each result carries its place.
		func placed() throws -> Bool {
			guard let t = tables.entries.values.first?.table.prefix(3) else { return false }
			guard form == .pieces, let probe else { return try placedNumbers() }
			let zeros = [
				MLXArray.zeros([1, width, k], dtype: .bfloat16), MLXArray.zeros([width, groups, 4], dtype: .float32),
				MLXArray.zeros([width, factors], dtype: .bfloat16),
			]
			guard let y = probe(zeros + t).first else { return false }
			try checkedEval(y)
			let v = y.asArray(Float.self)
			guard v.count == width * pieces * 2 * n else { return false }
			for m in 0 ..< width {
				let from = min(m / tile.rows * tile.rows, width - tile.rows)
				for i in 0 ..< pieces * 2 * n where v[m * pieces * 2 * n + i] != Float((m - from) * tile.columns + i % n % tile.columns) { return false }
			}
			return true
		}

		/// The serving product of form `runs` on whole numbers, one half group a row, scales 1 and biases -128: every sum has to stand in its
		/// place, off by no more than FP32 roundings can make it (as in `Qwen4ExpAccelQ8.checkSingle`), with sizes no smaller than itself.
		private func placedNumbers() throws -> Bool {
			let w = width, tasks = 4 * (joined ? 1 : runs), blocks = (w + tile.rows - 1) / tile.rows
			func half(_ m: Int) -> Int { (m * 37 + 5) % groups * 2 + m % 2 }  // of 32 columns
			func code(_ o: Int, _ c: Int) -> Int { c % 7 == 0 ? -128 : (c % 7 == 1 ? 127 : (c * 97 + o * 51) % 256 - 128) }
			var x = [Float](repeating: 0, count: w * k), limit = [Int](repeating: 0, count: w), codes = [Int8](repeating: 0, count: n * k)
			for m in 0 ..< w {
				let grid = 2 << (m / tile.rows % 4)
				for i in 0 ..< 32 {
					let j = (i + m * 7) % 32
					let a = j == 0 ? 128_000 * grid : (1 + (j * 13 + m * 5) % 15) * grid + (j <= m % 8 ? 1 : 0)
					x[m * k + half(m) * 32 + i] = Float((m + i) % 3 == 0 ? -a : a)
					limit[m] += (a % grid == 0 ? 0 : grid) + (a % (grid / 2) == 0 ? 0 : grid)
				}
			}
			for o in 0 ..< n { for c in 0 ..< k { codes[(o / 32 * groups + c / 64) * 2048 + c % 64 / 32 * 1024 + o % 32 * 32 + c % 32] = Int8(code(o, c)) } }
			let pair = concatenated([MLXArray.ones([n / 32, groups, 32], dtype: .bfloat16), full([n / 32, groups, 32], values: Float(-128)).asType(.bfloat16)], axis: 2)
			let factors = wide ? wideFactors : sets * groups
			let y = product([
				MLXArray(x, [1, w, k]).asType(.bfloat16), MLXArray.zeros([blocks * tile.rows, groups], dtype: .float32),
				MLXArray.ones([blocks * tile.rows, factors], dtype: .bfloat16), MLXArray(codes, [n, k]), contiguous(pair),
				MLXArray.ones([n, factors], dtype: .bfloat16),
			])
			guard y.count == 3 else { return false }
			try checkedEval(y)
			let v = y[0].asArray(Float.self), size = y[1].asArray(Float.self), bound = y[2].asArray(Float.self)
			guard v.count == w * tasks * n, size.count == v.count / 4, bound.count == w * n, bound.allSatisfy({ $0 == Float(factors) }) else { return false }
			for m in 0 ..< w {
				let g = half(m) / 2, own = g % 4 + 4 * (g / 4 / (groups / tasks))
				for task in 0 ..< tasks { for o in 0 ..< n {
					let at = (m * tasks + task) * n + o
					guard task == own else { if v[at] != 0 || size[at / 4] != 0 { return false } else { continue } }
					var truth = 0
					for c in half(m) * 32 ..< half(m) * 32 + 32 { truth += Int(x[m * k + c]) * code(o, c) }
					guard abs(Double(v[at]) - Double(truth)) <= Double(limit[m]), size[at / 4] >= 3 * abs(v[at]) else { return false }
				} }
			}
			return true
		}
	}

	/// `group`: the tiles a threadgroup, of `candidateGroups` for form `pieces` and of `runsGroups` for form `runs`.
	static func makePlan(rows w: Int, tables: Tables, group: TileGroup = TileGroup(tm: 1, tn: 1), pairedNorm: Bool = false, details: Set<Detail> = [], blind: Bool = false, joined: Bool = false, warm: Bool = false, pairs: Bool = false, fixed: Bool = false, wrong: Bool = false) -> Plan? {
		guard enabled, widths.contains(w), group.tm >= 1, group.tn >= 1, (n / tile.columns) % group.tn == 0,
			let text = Qwen4ExpHCFused.frontNormSource else { return nil }
		let split = tables.form == .pieces, blocks = (w + tile.rows - 1) / tile.rows, suffix = split ? "" : "_runs", sgs = group.sgs
		let paired = pairSteps && w == 104, halves = details.contains(.halves)
		let ordinary = split && closeFour && w == 128 ? 4 : (halves && w == 104 ? 6 : 8)
		let strips = details.contains(.closeTwelve) ? 12 : ordinary
		let one = pairedNorm && !split, threads = one ? 256 : 512
		let wide: Bool = one && details.contains(.wideBounds)
		let wideName: String = wide ? "_wide" : ""
		let wideMark: String = wide ? "#define HC_WIDE_FACTORS 1\n" : ""
		// Typed one by one: the judge's compiler gives up on long expressions.
		let normPair: String = one ? "_pair" : ""
		let normName: String = "qwen4_hc_front_norm" + suffix + normPair + wideName
		let octetNames: [String] = wide ? [] : ["octets"]
		let normOutputs: [String] = ["hidden", "normed", "grp", "lim"] + octetNames
		let normHead: String = one ? pairedNormSource : text
		let normRows: String = split ? rowsSource : runsRowsSource
		let normSource: String = normHead + normRows
		let pairMark: String = one ? "#define HC_PAIR_RUNS 1\n" : ""
		let normHeader: String = "using namespace metal;\n#define HC_WIDE_SUMS 1\n" + pairMark + wideMark + layout
		// Behind the joined product the closing finds one run a node.
		let left: Int = joined ? 1 : runs
		let joinedName: String = joined ? "_joined" : ""
		let joinedText: String = joined ? (joinedSource ?? "") : ""
		// `warm`: closings whose texts serve a launch of a few threadgroups too.
		let closeOne: String? = fixed ? fixedCloseSource(wrong: wrong) : closeSource
		let sparse: String? = closeOne.flatMap { warm ? sparing($0) : $0 }
		guard !joined || (!split && !joinedText.isEmpty), !warm || (joined && wide && !blind), let closeText = sparse else { return nil }
		let normKernel = MLXFast.metalKernel(
			name: normName, inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
			outputNames: normOutputs, source: normSource, header: normHeader, ensureRowContiguous: true)
		func norm(_ residual: Bool) -> Launch {
			if wide {
				return normKernel.prepare(
					template: [("T", DType.bfloat16), ("WT", tables.gains), ("H", 2048), ("RESIDUAL", residual), ("K", k), ("W", w)],
					grid: (threads, 4, w), threadGroup: (threads, 1, 1),
					outputShapes: [[1, w, k], [1, w, k], [blocks * tile.rows, groups], [blocks * tile.rows, wideFactors]],
					outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16])
			}
			return normKernel.prepare(
				template: [("T", DType.bfloat16), ("WT", tables.gains), ("H", 2048), ("RESIDUAL", residual), ("K", k)]
					+ (split ? [("LIM", factors)] : [("W", w)]),
				grid: (threads, 4, w), threadGroup: (threads, 1, 1),
				outputShapes: [[1, w, k], [1, w, k]] + (split ? [[w, groups, 4], [w, factors]] : [[blocks * tile.rows, groups], [blocks * tile.rows, sets * groups]])
					+ [[w, k / 8 + groups]],
				outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
		}
		// Both again, with their large outputs in arrays they are given (`Qwen4ExpRoundArrays`).
		let largeNames: [String] = ["hidden", "normed"] + octetNames
		func normAgain() -> Launch {
			let places: Int = blocks * tile.rows, factorCount: Int = wide ? wideFactors : sets * groups
			let kernel = MLXFast.metalKernel(
				name: normName + "_again", inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"] + largeNames,
				outputNames: ["grp", "lim"], source: normSource, header: normHeader, ensureRowContiguous: true, mutableInputs: largeNames)
			return kernel.prepare(
				template: [("T", DType.bfloat16), ("WT", tables.gains), ("H", 2048), ("RESIDUAL", true), ("K", k), ("W", w)],
				grid: (threads, 4, w), threadGroup: (threads, 1, 1),
				outputShapes: [[places, groups], [places, factorCount]], outputDTypes: [.float32, .bfloat16])
		}
		func productAgain() -> Launch {
			let kernel = MLXFast.metalKernel(
				name: "qwen4_hc_front_product_runs" + joinedName + wideName + "_again", inputNames: ["x", "grp", "lim", "codes", "co", "cl", "sums"],
				outputNames: ["sizes", "bounds"], source: joined ? joinedText : runsProductSource, header: matrixHeader + wideMark,
				ensureRowContiguous: true, mutableInputs: ["sums"])
			let lines: Int = w * 4 * left
			if joined {
				return kernel.prepare(
					template: [("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", 2), ("BESIDE", 1), ("BLOCKS", blocks)],
					grid: (64 * runs * ((blocks + 1) / 2), n / tile.columns, 5), threadGroup: (64 * runs, 1, 1),
					outputShapes: [[lines, n / 4], [w, n]], outputDTypes: [.float32, .float32])
			}
			return kernel.prepare(
				template: [("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", group.tm), ("BESIDE", group.tn), ("BLOCKS", blocks)],
				grid: (32 * (group.tn == 1 ? blocks : sgs * ((blocks + group.tm - 1) / group.tm)), n / tile.columns / group.tn, 4 * runs + 1),
				threadGroup: (32 * sgs, 1, 1), outputShapes: [[lines, n / 4], [w, n]], outputDTypes: [.float32, .float32])
		}
		func product(probe: Bool) -> Launch {
			if joined {
				return MLXFast.metalKernel(
					name: "qwen4_hc_front_product_runs_joined" + wideName, inputNames: ["x", "grp", "lim", "codes", "co", "cl"], outputNames: ["sums", "sizes", "bounds"],
					source: joinedText, header: matrixHeader + wideMark, ensureRowContiguous: true
				).prepare(
					template: [("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", 2), ("BESIDE", 1), ("BLOCKS", blocks)],
					grid: (64 * runs * ((blocks + 1) / 2), n / tile.columns, 5), threadGroup: (64 * runs, 1, 1),
					outputShapes: [[w * 4, n], [w * 4, n / 4], [w, n]], outputDTypes: [.float32, .float32, .float32])
			}
			guard split else {
				return MLXFast.metalKernel(
					name: "qwen4_hc_front_product_runs" + wideName, inputNames: ["x", "grp", "lim", "codes", "co", "cl"], outputNames: ["sums", "sizes", "bounds"],
					source: runsProductSource, header: matrixHeader + wideMark, ensureRowContiguous: true
				).prepare(
					template: [("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", group.tm), ("BESIDE", group.tn), ("BLOCKS", blocks)],
					// With tiles beside each other every threadgroup is whole, and the SIMD groups below the last tile return at once.
					grid: (32 * (group.tn == 1 ? blocks : sgs * ((blocks + group.tm - 1) / group.tm)), n / tile.columns / group.tn, 4 * runs + 1),
					threadGroup: (32 * sgs, 1, 1),
					outputShapes: [[w * 4 * runs, n], [w * 4 * runs, n / 4], [w, n]], outputDTypes: [.float32, .float32, .float32])
			}
			return MLXFast.metalKernel(
				name: "qwen4_hc_front_product" + (paired ? "_pair" : "") + (probe ? "_probe" : ""), inputNames: ["x", "grp", "lim", "w", "co", "cl"], outputNames: ["parts"],
				source: paired ? productSource.replacingOccurrences(of: "unroll(disable)", with: "unroll_count(2)") : productSource,
				header: matrixHeader + "#define PROBE \(probe ? 1 : 0)\n" + layout, ensureRowContiguous: true
			).prepare(
				template: [("K", k), ("N", n), ("W", w), ("MT", tile.rows), ("NT", tile.columns), ("TM", group.tm), ("TN", group.tn), ("LIM", factors)],
				grid: (32 * sgs * pieces, (blocks + group.tm - 1) / group.tm, (n / tile.columns) / group.tn), threadGroup: (32 * sgs, 1, 1),
				outputShapes: [[w, pieces, 2, n]], outputDTypes: [.float32])
		}
		// Typed one by one: the judge's compiler gives up on long expressions.
		let four = details.contains(.injectFour)
		let splitName = four ? "qwen4_hc_front_inject_four" : "qwen4_hc_front_inject_split"
		let injectName: String = splitInject ? splitName : "qwen4_hc_front_inject"
		let injectLanes: Int = splitInject ? 128 : 32
		let injectSource: String = four
			? "hc_lane_project<T, 4, 256, 1, 4>(x, inject_w, inject_s, inject_b, combined, combined, simdgroup_index_in_threadgroup, threadgroup_position_in_grid.y * 4u, thread_index_in_simdgroup);"
			: splitInject
			? "hc_lane_project<T, 4, 256, 1, 1>(x, inject_w, inject_s, inject_b, combined, combined, simdgroup_index_in_threadgroup, threadgroup_position_in_grid.y, thread_index_in_simdgroup);"
			: "hc_lane_project<T, 4, 256, 4, 1>(x, inject_w, inject_s, inject_b, combined, combined, 0u, threadgroup_position_in_grid.y, thread_index_in_simdgroup);"
		let injectHeader: String = "#include <metal_simdgroup_matrix>\n" + Qwen4ExpHCFused.frontLaneHeader
		let inject = MLXFast.metalKernel(
			name: injectName,
			inputNames: ["x", "inject_w", "inject_s", "inject_b"], outputNames: ["combined"],
			source: injectSource, header: injectHeader, ensureRowContiguous: true
		).prepare(
			template: [("T", DType.bfloat16)], grid: (injectLanes, four ? w / 4 : w, 1), threadGroup: (injectLanes, 1, 1),
			outputShapes: [[1, w, 260]], outputDTypes: [.bfloat16])
		let closeHalves: String = halves ? "_halves" : ""
		let closeBlind: String = blind ? "_blind" : ""
		let warmName: String = (warm ? "_warm" : "") + (pairs ? "_pairs" : "")
		let fixedName: String = fixed ? (wrong ? "_fixed_wrong" : "_fixed") : ""
		let closeName: String = "qwen4_hc_front_close" + suffix + joinedName + closeHalves + wideName + closeBlind + warmName + fixedName
		let closeParts: [String] = split ? ["parts"] : ["sums", "sizes", "bounds"]
		let closeInputs: [String] = ["x", "w", "sc", "bi"] + closeParts + octetNames + (pairs ? ["rates"] : [])
		let halvesMark: String = halves ? "#define LIST_HALVES 1\n" : ""
		let runsMark: String = split ? "" : "#define HC_FRONT_RUNS \(left)\n"
		let blindMark: String = blind ? "#define HC_BLIND 1\n" : ""
		let closeMarks: String = halvesMark + runsMark + wideMark + blindMark
		let forced: String = qwen4HCActHeader.replacingOccurrences(of: "\ninline T ", with: "\n[[clang::always_inline]] inline T ")
		let closeHeader: String = "using namespace metal;\n" + Qwen4ExpAccelQ8.upLoss + closeMarks + layout + (joined ? forced : qwen4HCActHeader)
		let closeKernel = MLXFast.metalKernel(
			name: closeName, inputNames: closeInputs,
			outputNames: ["rest", "up_grp", "up_lim", "up_oct"], source: closeText, header: closeHeader,
			ensureRowContiguous: true)
		let close = closeKernel.prepare(
			template: [("K", k), ("N", n), ("W", w), ("STRIPS", strips)], grid: (32 * strips * w, 1, 1), threadGroup: (32 * strips, 1, 1),
			outputShapes: [[1, w, n], [w, 4, 2], [w, 16], [w, 36]], outputDTypes: [.bfloat16, .float32, .bfloat16, .float32])
		/// A few threadgroups of a closing, their threads in two rows, by which the text knows that it stores nothing.
		func few(_ kernel: MLXFast.MLXFastKernel, _ strips: Int) -> Launch {
			kernel.prepare(
				template: [("K", k), ("N", n), ("W", w), ("STRIPS", strips)], grid: (16 * strips * Warm.groups, 2, 1), threadGroup: (16 * strips, 2, 1),
				outputShapes: [[1], [1], [1], [1]], outputDTypes: [.bfloat16, .float32, .bfloat16, .float32])
		}
		var closeFew: Qwen4ExpSpread.Twin? = warm ? Qwen4ExpSpread.Twin(few(closeKernel, strips), closeInTwo, width: w, other: nil) : nil
		// Eight SIMD groups for each half of the outputs.
		var closeTwo = Qwen4ExpSpread.Twin(close, closeInTwo, width: w, other: split || !halves || blind || wide ? nil : closeTwoSource.map {
			MLXFast.metalKernel(
				name: "qwen4_hc_front_close_two" + joinedName + (pairs ? "_pairs" : ""), inputNames: closeInputs, outputNames: ["rest", "up_grp", "up_lim", "up_oct"], source: $0, header: closeHeader,
				ensureRowContiguous: true
			).prepare(
				template: [("K", k), ("N", n), ("W", w), ("STRIPS", 8)], grid: (32 * 8 * 2 * w, 1, 1), threadGroup: (32 * 8, 1, 1),
				outputShapes: [[1, w, n], [w, 4, 2], [w, 16], [w, 36]], outputDTypes: [.bfloat16, .float32, .bfloat16, .float32])
		})
		// The same closing, in two threadgroups a row where that is wanted, with fewer outputs formed again.
		let inTwo: Bool = closeTwo.other != nil
		let shape: CloseShape? = closeSums ? closeShapes[w] : nil, half: Bool = shape?.half ?? inTwo
		var alikeText: String? = half ? closeTwoAlikeSource : closeAlikeSource
		if let shape { alikeText = alikeText.flatMap { summedInPlace($0, half: half, take: shape.take) } }
		if pairs {
			guard shape != nil, let text = alikeText.flatMap({ Qwen4ExpWideWindows.edited($0, pairedEdits) }) else { return nil }
			alikeText = text
		}
		if warm { alikeText = sparing(alikeText, half: half) }
		if closeAlike.widths.contains(w), !split, halves, !blind, wide || w == 104, let text = alikeText {
			let sgs: Int = shape?.groups ?? (inTwo ? 8 : strips), parts: Int = half ? 2 : 1
			let sumsName: String = shape.map { "_sums\($0.take)" } ?? ""
			let alikeName: String = "qwen4_hc_front_close" + (half ? "_two" : "") + "_alike" + sumsName + joinedName + wideName + warmName + fixedName
			let alikeHeader: String = closeHeader.replacingOccurrences(of: "\ninline T ", with: "\n[[clang::always_inline]] inline T ")
			let kernel = MLXFast.metalKernel(
				name: alikeName, inputNames: closeInputs, outputNames: ["rest", "up_grp", "up_lim", "up_oct"], source: text, header: alikeHeader,
				ensureRowContiguous: true)
			let launch: Launch = kernel.prepare(
				template: [("K", k), ("N", n), ("W", w), ("STRIPS", sgs)], grid: (32 * sgs * parts * w, 1, 1), threadGroup: (32 * sgs, 1, 1),
				outputShapes: [[1, w, n], [w, 4, 2], [w, 16], [w, 36]], outputDTypes: [.bfloat16, .float32, .bfloat16, .float32])
			closeTwo.first = (launch: launch, form: closeAlike)
			closeFew?.first = (launch: few(kernel, sgs), form: closeAlike)
		}
		var before: (norm: Launch, product: Launch)?
		if wide {
			guard let old = makePlan(rows: w, tables: tables, group: group, pairedNorm: true, details: details.subtracting([.wideBounds])) else { return nil }
			before = (norm: old.plain, product: old.product)
		}
		var plan = Plan(
			width: w, group: group, norm: norm(true), plain: norm(false), product: product(probe: false), probe: split ? product(probe: true) : nil,
			inject: inject, close: closeTwo, tables: tables, pairedNorm: one, details: details, before: before, joined: joined)
		plan.pairs = pairs
		if one, !blind, Qwen4ExpRoundArrays.enabled { plan.again = (norm: normAgain(), product: productAgain()) }
		if let closeFew {
			let packed: Int = blocks * tile.rows
			func normal(_ shape: [Int], _ seed: Int) -> MLXArray { MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed))).asType(.bfloat16) }
			let hyper: MLXArray = normal([1, w, k], 0x4846_2000), rest: MLXArray = normal([1, w, n], 0x4846_2100)
			let made: [MLXArray] = [MLXArray.zeros([packed, groups], dtype: .float32), MLXArray.zeros([packed, wideFactors], dtype: .bfloat16)]
			// Sums of 1 without losses close every output but the first of each half row, whose bound is infinite: one turn of the loop over the open ones.
			let open: MLXArray = MLXArray.full([w, 1], values: MLXArray(Float.infinity), dtype: .float32), shut: MLXArray = MLXArray.zeros([w, n / 2 - 1], dtype: .float32)
			let bounds: MLXArray = contiguous(concatenated([open, shut, open, shut], axis: 1))
			let parts: [MLXArray] = [MLXArray.ones([w * 4, n], dtype: .float32), MLXArray.zeros([w * 4, n / 4], dtype: .float32), bounds]
			let up: [MLXArray] = [
				rest, MLXArray.zeros([w, 4, 2], dtype: .float32), MLXArray.zeros([w, 16], dtype: .bfloat16), MLXArray.zeros([1, w, 260], dtype: .bfloat16),
			]
			let sums: MLXArray = MLXArray.zeros([w * 4, n], dtype: .float32)
			eval([hyper, sums] + made + parts + up)
			plan.warm = Warm(product: nil, close: closeFew, hyper: hyper, made: made, parts: parts, sums: sums, up: up)
		}
		return plan
	}

	/// This plan with the two norms of `Qwen4ExpLateResidual`; nil where the plan has another norm or a text has moved.
	static func withLate(_ base: Plan) -> Plan? {
		guard base.form == .runs, base.pairedNorm, let leaving = leavingNormSource, let second = secondNormSource else { return nil }
		let w: Int = base.width, wide: Bool = base.wide, tiled: Int = (w + tile.rows - 1) / tile.rows * tile.rows
		let wideMark: String = wide ? "#define HC_WIDE_FACTORS 1\n" : "", wideName: String = wide ? "_wide" : ""
		let header: String = "using namespace metal;\n#define HC_WIDE_SUMS 1\n#define HC_PAIR_RUNS 1\n" + wideMark + layout
		let octets: [String] = wide ? [] : ["octets"], small: [[Int]] = [[tiled, groups], [tiled, wide ? wideFactors : sets * groups]]
		func launch(_ name: String, _ front: String, _ before: [String], _ hidden: [String], again: Bool) -> Launch {
			let large: [String] = hidden + ["normed"] + octets
			let inputs: [String] = ["hyper"] + before + ["branch", "inject", "weight", "eps", "inv"] + (again ? large : [])
			let outputs: [String] = again ? ["grp", "lim"] : hidden + ["normed", "grp", "lim"] + octets
			let streams: [[Int]] = Array(repeating: [1, w, k], count: hidden.count + 1), octetShapes: [[Int]] = wide ? [] : [[w, k / 8 + groups]]
			let streamTypes: [DType] = Array(repeating: .bfloat16, count: hidden.count + 1), octetTypes: [DType] = wide ? [] : [.float32]
			let kernel = MLXFast.metalKernel(
				name: "qwen4_hc_front_norm_" + name + wideName + (again ? "_again" : ""), inputNames: inputs, outputNames: outputs,
				source: front + runsRowsSource, header: header, ensureRowContiguous: true, mutableInputs: again ? large : [])
			return kernel.prepare(
				template: [("T", DType.bfloat16), ("WT", base.tables.gains), ("H", 2048), ("RESIDUAL", true), ("K", k), ("W", w)],
				grid: (256, 4, w), threadGroup: (256, 1, 1), outputShapes: again ? small : streams + small + octetShapes,
				outputDTypes: again ? [.float32, .bfloat16] : streamTypes + [.float32, .bfloat16] + octetTypes)
		}
		func both(_ name: String, _ front: String, _ before: [String], _ hidden: [String]) -> Plan.Late {
			let own: Launch = launch(name, front, before, hidden, again: false)
			return (own: own, again: base.again == nil ? nil : launch(name, front, before, hidden, again: true))
		}
		var plan = base
		plan.late = (leaves: both("leaves", leaving, [], []), second: both("second", second, ["branch0", "inject0"], ["hidden"]))
		return plan
	}

	/// `base` with the closings that read four steps' scales and biases at once (`closePairs`). Norm, product and injection stay.
	static func pairedReads(_ base: Plan) -> Plan? {
		guard closePairs, base.form == .runs, !base.pairs, base.warm == nil, base.tables.entries.values.allSatisfy({ $0.rates != nil }),
			let other = makePlan(rows: base.width, tables: base.tables, group: base.group, pairedNorm: base.pairedNorm, details: base.details, joined: base.joined, pairs: true),
			other.spread.count == base.spread.count, !other.spread.isEmpty
		else { return nil }
		var plan = base
		plan.close = other.close
		plan.pairs = true
		return plan
	}
	/// On a closing of `summedInPlace`.
	private static let pairedEdits: [(String, String)] = [
		("    constexpr float back = 0x1p24f;\n", ""),
		(" const device bfloat* sp[TAKE]; const device bfloat* bp[TAKE];", " const device uint4* rp[TAKE];"),
		(" sp[r] = sc + to[r] * G + (lane >> 3u); bp[r] = bi + to[r] * G + (lane >> 3u); }", " rp[r] = (const device uint4*)rates + to[r] * P + (lane >> 3u); }"),
		("      _Pragma(\"clang loop unroll_count(4)\")\n      for (int i = 0; i < int(P); ++i) {\n", """
			      for (int four = 0; four < int(P); four += 4) {
			      uint4 rate[TAKE];
			      _Pragma("clang loop unroll(full)")
			      for (uint r = 0; r < TAKE; ++r) rate[r] = rp[r][four];
			      _Pragma("clang loop unroll(full)")
			      for (int i = four; i < four + 4; ++i) {

			"""),
		("          sum[r] += fma(float(sp[r][i * 4]) * back, q, sm * float(bp[r][i * 4]));\n        }\n      }\n", """
			          const bfloat2 both = as_type<bfloat2>(rate[r][i - four]);
			          sum[r] += fma(float(both.x), q, sm * float(both.y));
			        }
			      }
			      }

			"""),
	]

	/// The norm without its write of the residual.
	private static let leavingNormSource: String? = Qwen4ExpWideWindows.edited(pairedNormSource, [("      hidden[base + i] = h;\n", "")])
	/// The norm behind a mixer that left its residual out: that one's branch first, each product and each sum rounded as there.
	private static let secondNormSource: String? = Qwen4ExpWideWindows.edited(pairedNormSource, [("""
      T weighted = b * g;
      h = hyper[base + i] + weighted;

""", """
      T weighted = b * g;
      T first = branch0[branch_base + i] * inject0[tok * 4 + stream];
      h = hyper[base + i] + first;
      h = h + weighted;

""")])

	/// The plan that serves at 128 rows, with `Warm`. Its launches keep their threadgroups; the texts tell a launch of a few by the shape of these.
	static func warmed(_ base: Plan) -> Plan? {
		guard Warm.enabled, base.width == 128, base.joined, base.wide, base.near, base.warm == nil,
			let same = makePlan(rows: base.width, tables: base.tables, group: base.group, pairedNorm: base.pairedNorm, details: base.details, joined: true, warm: true, pairs: base.pairs),
			var plan = shortTurns(same, ordered: base.ordered, within: base.within), plan.warm?.product != nil, plan.spread.count == base.spread.count
		else { return nil }
		plan.apart = base.apart
		return plan
	}

	// MARK: Other shapes of two launches at 104 rows, on top of the race's winner

	/// The closing in two threadgroups a row, 128 outputs each, at 104 rows, where it stands in for `closeTwelve`. At 128 rows a row has eight SIMD
	/// groups already, and both halves would form the octets' sums of the whole row. Slower than one threadgroup of twelve inside a round, so only
	/// with `DARKBLOOM_QWEN4_HC_CLOSE_TWO=1`.
	private static let closeInTwo = Qwen4ExpSpread.Form("HC_CLOSE_TWO", at: [104], standard: false)
	/// An open output whose two possible values activate to the same bits is not formed again (`alike`), at 104 and 128 rows.
	/// `DARKBLOOM_QWEN4_HC_CLOSE_SAME_ACTIVATION=0`: it is.
	private static let closeAlike = Qwen4ExpSpread.Form("HC_CLOSE_SAME_ACTIVATION")

	/// The closing with the octets' sums formed where they are used (`summedInPlace`): half a row a threadgroup or a whole one, SIMD groups, open outputs
	/// a turn. It is checked and serves as `closeAlike` does. `DARKBLOOM_QWEN4_HC_CLOSE_SUMS_IN_PLACE=0`: the sums from an array.
	private struct CloseShape { let half: Bool, groups: Int, take: Int }
	private static let closeSums = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_CLOSE_SUMS_IN_PLACE")
	private static let closeShapes: [Int: CloseShape] = [104: CloseShape(half: false, groups: 8, take: 2), 128: CloseShape(half: false, groups: 12, take: 2)]

	/// Form `runs` with its product in tiles of 16 rows by 64 columns, two SIMD groups a threadgroup, the pieces of a tile next to each other in
	/// the grid. Alternating requests: 0.044 ms less with 24 and 104 rows. `DARKBLOOM_QWEN4_HC_FRONT_TILES_1X2=0`: the race's winner.
	static let columnTilesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_TILES_1X2")
	static func columnTiles(_ base: Plan) -> Plan? {
		guard columnTilesEnabled, base.form == .runs, !base.wide || base.width == 104,
			let source = tasksFirstSource
		else { return nil }
		let w = base.width, blocks = (w + tile.rows - 1) / tile.rows, group = TileGroup(tm: 1, tn: 2), threads = 32 * group.sgs
		var plan = base
		plan.group = group
		plan.product = MLXFast.metalKernel(
			name: "qwen4_hc_front_product_runs_tasks_first" + (base.wide ? "_wide" : ""), inputNames: ["x", "grp", "lim", "codes", "co", "cl"], outputNames: ["sums", "sizes", "bounds"],
			source: source, header: matrixHeader + (base.wide ? "#define HC_WIDE_FACTORS 1\n" : ""), ensureRowContiguous: true
		).prepare(
			template: [("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", group.tm), ("BESIDE", group.tn), ("BLOCKS", blocks)],
			grid: (threads * (4 * runs + 1), n / tile.columns / group.tn, blocks), threadGroup: (threads, 1, 1),
			outputShapes: [[w * 4 * runs, n], [w * 4 * runs, n / 4], [w, n]], outputDTypes: [.float32, .float32, .float32])
		plan.again?.product = MLXFast.metalKernel(
			name: "qwen4_hc_front_product_runs_tasks_first" + (base.wide ? "_wide" : "") + "_again", inputNames: ["x", "grp", "lim", "codes", "co", "cl", "sums"], outputNames: ["sizes", "bounds"],
			source: source, header: matrixHeader + (base.wide ? "#define HC_WIDE_FACTORS 1\n" : ""), ensureRowContiguous: true, mutableInputs: ["sums"]
		).prepare(
			template: [("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", group.tm), ("BESIDE", group.tn), ("BLOCKS", blocks)],
			grid: (threads * (4 * runs + 1), n / tile.columns / group.tn, blocks), threadGroup: (threads, 1, 1),
			outputShapes: [[w * 4 * runs, n / 4], [w, n]], outputDTypes: [.float32, .float32])
		return plan
	}

	/// From `d1c74287-5120-4238-9659-1276a1e9d8ea` (Meganpark980320): the two runs of a node in one threadgroup, two tiles below each other, four SIMD
	/// groups. They are added there in the closing's order and charged as there, so the closing reads half as many sums. At 128 rows, and at 104,
	/// where the seventh tile stands alone: the product loses 0.3 us a mixer there and the closing gains 1.2 (offline).
	/// `DARKBLOOM_QWEN4_HC_FRONT_JOIN_RUNS=0`: the runs apart; `DARKBLOOM_QWEN4_HC_FRONT_JOIN_RUNS_104=0`: at 104 rows.
	static func joinedRuns(_ base: Plan) -> Plan? {
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_JOIN_RUNS"), base.form == .runs, base.apart.isEmpty,
			base.width == 128 || (base.width == 104 && base.wide && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_JOIN_RUNS_104")),
			var plan = makePlan(rows: base.width, tables: base.tables, group: base.group, pairedNorm: base.pairedNorm, details: base.details, joined: true)
		else { return nil }
		plan.apart = [base]
		return plan
	}

	private static let tasksFirstSource: String? = Qwen4ExpWideWindows.edited(runsProductSource, [
		("const uint tile = threadgroup_position_in_grid.x * uint(TOGETHER)", "const uint tile = threadgroup_position_in_grid.z * uint(TOGETHER)"),
		("task = threadgroup_position_in_grid.z;", "task = threadgroup_position_in_grid.x;"),
	])

	/// The product of `columnTiles` or `joinedRuns` with other steps around the same ones: codes decoded by hand, a turn's reads at fixed distances from
	/// four addresses a lane works out once. Same products, sums and sizes. `DARKBLOOM_QWEN4_HC_FRONT_TEXT=0`: as before.
	static func shortTurns(_ base: Plan) -> Plan? { shortTurns(base, ordered: false) }
	/// `shortTurns` of `joinedRuns` with its threadgroups in one row: all products ahead of all allowances, which take a third of the time.
	/// `DARKBLOOM_QWEN4_DEAL_MIXERS_DOWN_128=0`: the allowances between them.
	static func ordered(_ base: Plan) -> Plan? {
		guard base.joined, base.near, base.warm == nil, base.width != 128 || Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_DEAL_MIXERS_DOWN_128") else { return nil }
		return shortTurns(base, ordered: true)
	}
	/// `ordered` without threadgroups for the allowances. A product's threadgroup has two SIMD groups that hand the second run over and are done; in 32
	/// of the 128 they form the allowance of their tile behind the same barrier. Same factors, same tiles, each written once.
	/// Offline, 81 mixers in a chain: 0.035 to 0.039 ms less. `DARKBLOOM_QWEN4_HC_DOWN_BOUNDS_WITHIN=0`: threadgroups of their own.
	static func within(_ base: Plan) -> Plan? {
		guard base.width == 128, base.ordered, base.warm == nil, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_BOUNDS_WITHIN") else { return nil }
		return shortTurns(base, ordered: true, within: true)
	}
	/// The text of `ordered` with its step for the allowance moved behind the barrier. nil where a line has moved.
	/// By turns of 8 threadgroups for 40 cores the first two of each 8 have a fourth product to come: their allowance goes to the next node's.
	/// The closing's loop over the open outputs with its reads at fixed distances from addresses that a lane works out once. The same values, products
	/// and sums in the same order. After `b96c38af` (iwantaname21). At 104 and 128 rows. `DARKBLOOM_QWEN4_HC_CLOSE_TEXT=0`: as before.
	/// `wrong`: a planted fault for the load check, every step with the bias of the first.
	static func fixedCloses(_ base: Plan, wrong: Bool = false) -> Plan? {
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_CLOSE_TEXT"), base.width == 104 || base.width == 128, base.form == .runs, !base.fixed, base.warm == nil
		else { return nil }
		guard let made = makePlan(
			rows: base.width, tables: base.tables, group: base.group, pairedNorm: base.pairedNorm, details: base.details, joined: base.joined, fixed: true, wrong: wrong),
			made.spread.count == base.spread.count
		else {
			say("W=\(base.width): closing with fixed reads not built")
			return nil
		}
		var plan = base
		plan.close = made.close
		plan.fixed = true
		return plan
	}
	private static func fixedCloseSource(wrong: Bool) -> String? {
		Qwen4ExpWideWindows.edited(closeSource, fixedCloseEdits + (wrong ? [("sm * float(bl[r][i * 4])", "sm * float(bl[r][0])")] : []))
	}
	private static let fixedCloseEdits: [(String, String)] = [
		("      _Pragma(\"clang loop unroll_count(4)\")\n      for (uint i = 0; i < P; ++i) {\n        const uint4 xw = xr[i * 32u + lane]; const bfloat4 a", """
      const device uint4* const xl = xr + lane; const auto ol = octet + lane;
      const device uint2* cl[TAKE]; const device bfloat* sl[TAKE]; const device bfloat* bl[TAKE];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < TAKE; ++r) {
        cl[r] = (const device uint2*)((const device uchar*)w + (to[r] * uint(K) + lane * 8u));
        sl[r] = sc + (to[r] * G + (lane >> 3u)); bl[r] = bi + (to[r] * G + (lane >> 3u));
      }
      _Pragma("clang loop unroll_count(4)")
      for (int i = 0; i < int(P); ++i) {
        const uint4 xw = xl[i * 32]; const bfloat4 a
"""),
		("        const float sm = octet[i * 32u + lane];\n", "        const float sm = ol[i * 32];\n"),
		("          const uint2 ww = CODES(to[r] * uint(K) + i * 256u + lane * 8u);\n", "          const uint2 ww = cl[r][i * 32];\n"),
		("          const uint c = to[r] * G + i * 4u + (lane >> 3u);\n          sum[r] += fma(float(sc[c]) * back, q, sm * float(bi[c]));",
			"          sum[r] += fma(float(sl[r][i * 4]) * back, q, sm * float(bl[r][i * 4]));"),
	]
	private static func withinEdits(_ text: String, warm: Bool) -> String? {
		let own: String = "own != 0u && task == (group % 8u < 2u ? 1u : 0u)", head: String = "if (task == TASKS) {\n  if (own != 0u || !here) return;\n"
		guard let from = text.range(of: head), let to = text.range(of: "const uint node = task"), from.upperBound < to.lowerBound else { return nil }
		let step: String = "if (bound) {\n" + text[from.upperBound ..< to.lowerBound], rest: String = String(text[..<from.lowerBound]) + text[to.lowerBound...]
		let turns: [(String, String)] = warm ? [("(few ? 1u : STEPS)", "(few ? (bound ? 0u : 1u) : STEPS)")] : []
		return Qwen4ExpWideWindows.edited(rest, turns + [
			("const bool here = true;\n", "const bool here = true, bound = " + (warm ? "few ? task == TASKS : " : "") + own + ";\n"),
			("threadgroup_barrier(mem_flags::mem_threadgroup);\n", "threadgroup_barrier(mem_flags::mem_threadgroup);\n" + step),
		])
	}
	private static func orderEdits(warm: Bool, whole: Bool) -> [(String, String)] {
		let task: String = warm ? "few ? (threadgroup_position_in_grid.z & 1u) * TASKS : threadgroup_position_in_grid.z;" : "threadgroup_position_in_grid.z;"
		let group: String = warm ? "few ? (threadgroup_position_in_grid.z & 1u) * 128u : threadgroup_position_in_grid.x" : "threadgroup_position_in_grid.x"
		return [
			("""
const uint tile = threadgroup_position_in_grid.x * uint(TOGETHER) + sid % uint(TOGETHER), task = \(task)
const uint nt = threadgroup_position_in_grid.y, own = sid / uint(TOGETHER), lane = thread_index_in_simdgroup;
const bool here = tile < uint(BLOCKS);

""", """
const uint group = \(group), own = sid / 2u, unit = sid % 2u, lane = thread_index_in_simdgroup;
const uint tile = group % 4u * 2u + unit, nt = group / 4u % 8u, task = group / 32u;
const bool here = \(whole ? "true" : "tile < uint(BLOCKS)");

"""),
			("(sid % uint(TOGETHER)) * uint(RUNS)", "unit * uint(RUNS)"),
		]
	}
	private static func shortTurns(_ base: Plan, ordered: Bool, within: Bool = false) -> Plan? {
		let w = base.width, blocks = (w + tile.rows - 1) / tile.rows
		guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_FRONT_TEXT"), base.form == .runs, base.joined ? base.wide : (w == 104 && base.group == TileGroup(tm: 1, tn: 2)),
			let turns = (base.joined ? joinedSource : tasksFirstSource).flatMap({ Qwen4ExpWideWindows.edited($0, shortEdits) }),
			let told = base.warm == nil ? turns : Qwen4ExpWideWindows.edited(turns, fewEdits),
			let dealt = !ordered ? told : Qwen4ExpWideWindows.edited(told, orderEdits(warm: base.warm != nil, whole: blocks % 2 == 0)),
			let source = !within ? dealt : withinEdits(dealt, warm: base.warm != nil)
		else { return nil }
		guard Qwen4ExpSettledQ8.nearLayout(3 * groups / 4) else {
			say("W=\(w), short turns unavailable, incompatible fragment layout")
			return nil
		}
		let kernel = MLXFast.metalKernel(
			name: "qwen4_hc_front_product_runs" + (base.joined ? "_joined" : "_tasks_first") + (base.wide ? "_wide" : "") + "_near" + (base.warm == nil ? "" : "_warm") + (ordered ? "_ordered" : "") + (within ? "_within" : ""),
			inputNames: ["x", "grp", "lim", "codes", "co", "cl"], outputNames: ["sums", "sizes", "bounds"],
			source: source, header: matrixHeader + (base.wide ? "#define HC_WIDE_FACTORS 1\n" : ""), ensureRowContiguous: true)
		let left: Int = base.joined ? 1 : runs, columns: Int = n / tile.columns
		let shapes: [[Int]] = [[w * 4 * left, n], [w * 4 * left, n / 4], [w, n]]
		let usual: (Int, Int, Int) = base.joined ? (64 * runs * ((blocks + 1) / 2), columns, 5) : (64 * (4 * runs + 1), columns / 2, blocks)
		let grid: (Int, Int, Int) = ordered ? (64 * runs * (within ? 128 : 160), 1, 1) : usual
		var plan = base
		plan.ordered = ordered
		plan.within = within
		let template: [(String, any KernelTemplateArg)] =
			[("K", k), ("N", n), ("W", w), ("RUNS", runs), ("TOGETHER", base.joined ? 2 : 1), ("BESIDE", base.joined ? 1 : 2), ("BLOCKS", blocks)]
		plan.product = kernel.prepare(
			template: template, grid: grid, threadGroup: (base.joined ? 64 * runs : 64, 1, 1), outputShapes: shapes, outputDTypes: [.float32, .float32, .float32])
		plan.warm?.product = kernel.prepare(
			template: template, grid: (32, 1, Warm.groups), threadGroup: (32, 1, 1), outputShapes: [[1], [1], [1]], outputDTypes: [.float32, .float32, .float32])
		// The same behind the first mixer of a round, whose sums go to an array it is given (`Qwen4ExpRoundArrays`).
		let own = MLXFast.metalKernel(
			name: "qwen4_hc_front_product_runs" + (base.joined ? "_joined" : "_tasks_first") + (base.wide ? "_wide" : "") + "_near" + (base.warm == nil ? "" : "_warm") + (ordered ? "_ordered" : "") + (within ? "_within" : "") + "_again",
			inputNames: ["x", "grp", "lim", "codes", "co", "cl", "sums"], outputNames: ["sizes", "bounds"],
			source: source, header: matrixHeader + (base.wide ? "#define HC_WIDE_FACTORS 1\n" : ""), ensureRowContiguous: true, mutableInputs: ["sums"])
		plan.again?.product = own.prepare(
			template: template, grid: grid, threadGroup: (base.joined ? 64 * runs : 64, 1, 1), outputShapes: Array(shapes.dropFirst()), outputDTypes: [.float32, .float32])
		if plan.again != nil {
			plan.warm?.again = own.prepare(
				template: template, grid: (32, 1, Warm.groups), threadGroup: (32, 1, 1), outputShapes: [[1], [1]], outputDTypes: [.float32, .float32])
		}
		plan.near = true
		return plan
	}
	/// A product's text that serves `Warm.product` too, whose threadgroups are one SIMD group: one step of the first run or the bounds, nothing stored.
	private static let fewEdits: [(String, String)] = [
		("const uint sid = simdgroup_index_in_threadgroup;\n", "const uint sid = simdgroup_index_in_threadgroup;\nconst bool few = threads_per_threadgroup.x == 32u;\n"),
		("task = threadgroup_position_in_grid.z;", "task = few ? (threadgroup_position_in_grid.z & 1u) * TASKS : threadgroup_position_in_grid.z;"),
		("i < from + STEPS; ++i", "i < from + (few ? 1u : STEPS); ++i"),
		("m0 = min(first, uint(W) - 16u);", "m0 = min(first, uint(W) - 16u), keep = few ? ~0u : first;"),
		("if (m >= first) *(device float4*)(bounds", "if (m >= keep) *(device float4*)(bounds"),
		// Such a group has no second run: nothing may be read from the other groups' places.
		("// The first run, then the others;", "if (few) return;\n// The first run, then the others;"),
	]
	/// A closing's text that serves `Warm.close` too, whose threadgroups have two rows of threads: nothing stored.
	private static func sparing(_ source: String?, half: Bool = false) -> String? {
		let layout: String = "static_assert(FOURS <= SGS * 32u && KP % 4u == 0u, \"layout\");\n", rest: String = "*(device uint4*)(rest + m * uint(N) + col) = raw;"
		if half {
			return source.flatMap {
				Qwen4ExpWideWindows.edited($0, [
					(layout, layout + "const bool keep = threads_per_threadgroup.y == 1u;\n"), ("if (lane < 16u) " + rest, "if (keep && lane < 16u) " + rest),
					("if (lane < 16u) up_oct[", "if (keep && lane < 16u) up_oct["), ("if (lane == 0u || lane == 8u) {\n  const uint g", "if (keep && (lane == 0u || lane == 8u)) {\n  const uint g"),
				])
			}
		}
		return source.flatMap {
			Qwen4ExpWideWindows.edited($0, [
				(layout, layout + "const bool keep = threads_per_threadgroup.y == 1u;\n"), (rest, "if (keep) " + rest),
				("up_oct[m * 36u + lane] = s;", "if (keep) up_oct[m * 36u + lane] = s;"),
				("if ((lane & 7u) == 0u) {\n  const uint g", "if (keep && (lane & 7u) == 0u) {\n  const uint g"),
			])
		}
	}
	private static let shortEdits: [(String, String)] = [
		(#"""
using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>; using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
PLACES(d)
"""#, #"""
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
PLACES(d)
// Codes and rows by hand, at fixed distances from addresses that a lane works out once.
constexpr int AV = 4, BV = 8;
struct Half { ushort4 a[AV]; uint b[BV]; };
#define READ(to, x_, c_) { \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < AV; ++c) to.a[c] = *(const device ushort4*)((x_) + (c & 1) * 8 * K + ((c >> 1) & 1) * 16); \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < BV; ++c) to.b[c] = *(const device uint*)((c_) + (c & 1) * 256 + (c >> 2) * 16 + ((c >> 1) & 1) * 512); }
#define TIMES(op, of) { \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < AV; ++c) { const bfloat4 v_ = as_type<bfloat4>(of.a[c]); ca[uint16_t(4 * c)] = v_.x; ca[uint16_t(4 * c + 1)] = v_.y; ca[uint16_t(4 * c + 2)] = v_.z; ca[uint16_t(4 * c + 3)] = v_.w; } \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < BV; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
  op.run(ca, cb, d); }
const auto a0_ = ca.get_multidimensional_index(uint16_t(0)), b0_ = cb.get_multidimensional_index(uint16_t(0));
const device bfloat* xl = x + (m0 + uint(a0_[1])) * uint(K) + uint(a0_[0]);
const device int8_t* yl = codes + nt * G * 2048u + uint(b0_[1]) * 32u + uint(b0_[0]);
const device bfloat* kl = co + nt * G * 64u + ni[0];
const device float* gl = grp + tile * G * 16u + mi[0];
"""#),
		(#"""
  const uint g = 4u * i + node, block = nt * G + g;
  #define RUN(h) {     AT rows(const_cast<device bfloat*>(x) + m0 * uint(K) + g * 64u + (h) * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K});     YT columns(const_cast<device int8_t*>(codes) + block * 2048u + (h) * 1024u, extents<int32_t, 32, 32>());     op.run(rows, columns, d); }
  RUN(0u)
  float4 s[2], bp[2]; float gx[2];
  _Pragma("clang loop unroll(full)")
  for (uint h = 0; h < 2u; ++h) {
    const device bfloat* pair = co + block * 64u + ni[2u * h];
    s[h] = float4(*(const device bfloat4*)pair); bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(pair + 32)));
    gx[h] = grp[(tile * G + g) * 16u + mi[h]];
  }
  EACH tot[c] = fma(FOUR(d), s[c >> 1u], tot[c]);
  RUN(1u)
"""#, #"""
  const int g = int(4u * i + node);
  const device bfloat* x_ = xl + g * 64; const device int8_t* c_ = yl + g * 2048; const device bfloat* k_ = kl + g * 64; const device float* s_ = gl + g * 16;
  Half h0, h1; READ(h0, x_, c_) READ(h1, x_ + 32, c_ + 1024)
  float4 s[2], bp[2]; float gx[2];
  _Pragma("clang loop unroll(full)")
  for (int h = 0; h < 2; ++h) { s[h] = float4(*(const device bfloat4*)(k_ + 16 * h)); bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(k_ + 32 + 16 * h))); gx[h] = s_[8 * h]; }
  TIMES(op, h0)
  EACH tot[c] = fma(FOUR(d), s[c >> 1u], tot[c]);
  TIMES(op, h1)
"""#),
	]

	// MARK: Inputs for the checks and the race, at load

	/// Hyper streams for the checks beside plain normal ones: a few large columns, sizes spread over 2^24, an offset with empty groups, rows
	/// with a few values so small that the allowance does not hold (all outputs open), then too small for the short form of the closing too.
	static func probes(_ w: Int) -> [MLXArray] {
		var all = Qwen4ExpAccelQ8.probes(w: w, k: k)
		let x: MLXArray = MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x4846_0000 + w)))
		let few: MLXArray = MLXRandom.uniform(0.0 ..< 1.0, [1, w, k], key: MLXRandom.key(UInt64(0x4846_1000 + w)))
		let rows: MLXArray = (MLXArray(0 ..< Int32(w)).reshaped([1, w, 1]) % 3) .== 1
		all.append(contiguous(which((few .< Float(0.001)) .&& rows, x * Float(0x1p-110), x).asType(.bfloat16)))
		return all
	}

	/// A stream like a recorded one for the race: the closing's time goes with the open outputs, 6 % of them on recorded calls (sums of about
	/// -15 almost everywhere) and 13 to 17 % on normal values (sums around 0). So normal values, and along the rows of the mixer's own
	/// weights as much as brings its middle output to -12: 3 to 7 % open. Nothing else serves or checks with it.
	static func recordedLike(_ m: Qwen4ExpGatedResidual, _ x: MLXArray) -> MLXArray? {
		guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases else { return nil }
		let w: MLXArray = dequantized(q.weight, scales: q.scales, biases: b, groupSize: 64, bits: 8).asType(.float32)
		let size: MLXArray = sum(w * w, axis: 1, keepDims: true) + Float(1e-20)
		let along: MLXArray = sum(w / size, axis: 0)
		let reach: MLXArray = sorted(matmul(w, along))[n / 2]
		let gain: MLXArray = m.hcNorm.weight.asType(.float32).reshaped([k]) + Float(1)
		let shift: MLXArray = which(abs(gain) .> Float(0.05), along / gain, Float(0)) * (Float(-12) / reach)
		let y: MLXArray = x.asType(.float32) * Float(4) + shift.reshaped([1, 1, k])  // x: normal values of size 1 / 4
		return contiguous(y.asType(.bfloat16))
	}

	/// A closing whose loop over the open outputs forms the sum of each octet of x itself, seven additions for all outputs of a turn. Before, every row
	/// began with a pass that put its 1,024 sums into threadgroup memory (128 rows) or read them back from the norm's launch (104). The range of x needs
	/// no pass of its own either: a row with a value outside it has infinite factors, so none of its outputs has a bound, and the slow loop takes it.
	private static func summedInPlace(_ source: String, half: Bool, take: Int) -> String? {
		func cut(_ text: String?, _ from: String, _ through: String, _ with: String) -> String? {
			guard let text, text.components(separatedBy: from).count == 2, let a = text.range(of: from),
				let b = text.range(of: through, range: a.upperBound ..< text.endIndex) else { return nil }
			return String(text[..<a.lowerBound]) + with + String(text[b.upperBound...])
		}
		var text: String? = cut(source, "#ifdef HC_WIDE_FACTORS\n// The octets' sums of the row", "#endif\n", "")
		text = cut(text, "  #ifdef HC_WIDE_FACTORS\n  bool fits = true;", "  #endif\n", "  const bool fits = both > 0xffffu;\n")
		let me: String = half ? "lane" : "me", start: String = half ? "before" : "sid * 128u"
		text = text.flatMap { Qwen4ExpWideWindows.edited($0, [
			("uint own = 0u;\n#ifdef", "uint own = 0u; bool bounded = false;\n#ifdef"),
			("  acts[\(me)] = bfloat4(tot);\n", "  acts[\(me)] = bfloat4(tot); bounded = any(sure);\n"),
			("  if (lane == 0u) counts[sid] = all4;\n  for (uint at = \(start)",
				"  const bool some = simd_any(bounded);\n  if (lane == 0u) counts[sid] = all4 | (some ? 0x10000u : 0u);\n  for (uint at = \(start)"),
			half ? ("const uint total = counts[0];\n", "const uint both = counts[0], total = both & 0xffffu;\n")
				: ("const uint left = counts[0], total = left + counts[1];\n", "const uint both = counts[0] + counts[1], left = counts[0] & 0xffffu, total = both & 0xffffu;\n"),
			("""
      _Pragma("clang loop unroll_count(4)")
      for (uint i = 0; i < P; ++i) {
        const uint4 xw = xr[i * 32u + lane]; const bfloat4 a = as_type<bfloat4>(xw.xy), b = as_type<bfloat4>(xw.zw);
        const float sm = octet[i * 32u + lane];

""", """
      // Addresses worked out once.
      const device uint4* const xp = xr + lane; const device uint2* cp[TAKE]; const device bfloat* sp[TAKE]; const device bfloat* bp[TAKE];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < TAKE; ++r) { cp[r] = (const device uint2*)w + to[r] * uint(K / 8) + lane; sp[r] = sc + to[r] * G + (lane >> 3u); bp[r] = bi + to[r] * G + (lane >> 3u); }
      _Pragma("clang loop unroll_count(4)")
      for (int i = 0; i < int(P); ++i) {
        const uint4 xw = xp[i * 32]; const bfloat4 a = as_type<bfloat4>(xw.xy), b = as_type<bfloat4>(xw.zw);
        float sm = float(a.x) + float(a.y); sm += float(a.z); sm += float(a.w); sm += float(b.x); sm += float(b.y); sm += float(b.z); sm += float(b.w);

"""),
			("          const uint2 ww = CODES(to[r] * uint(K) + i * 256u + lane * 8u);\n", "          const uint2 ww = cp[r][i * 32];\n"),
			("""
          const uint c = to[r] * G + i * 4u + (lane >> 3u);
          sum[r] += fma(float(sc[c]) * back, q, sm * float(bi[c]));

""", "          sum[r] += fma(float(sp[r][i * 4]) * back, q, sm * float(bp[r][i * 4]));\n"),
			("        sum += fma(float(sc[c]), q, octet[i * 32u + lane] * float(bi[c]));\n", """
        float sm = a.x + a.y; sm += a.z; sm += a.w; sm += b.x; sm += b.y; sm += b.z; sm += b.w;
        sum += fma(float(sc[c]), q, sm * float(bi[c]));

"""),
		]) }
		guard take == 4 else { return text }
		// Four outputs at once: the first two levels of the closing tree leave each lane of four with one of them.
		return text.flatMap { Qwen4ExpWideWindows.edited($0, [
			("TAKE = 2u;", "TAKE = 4u;"),
			("""
      const bool upper = (lane & 1u) != 0u;
      float v = (upper ? sum[1] : sum[0]) + simd_shuffle_xor(upper ? sum[0] : sum[1], ushort(1));

""", """
      const bool odd1 = (lane & 1u) != 0u, odd2 = (lane & 2u) != 0u;
      const float v01 = (odd1 ? sum[1] : sum[0]) + simd_shuffle_xor(odd1 ? sum[0] : sum[1], ushort(1)), v23 = (odd1 ? sum[3] : sum[2]) + simd_shuffle_xor(odd1 ? sum[2] : sum[3], ushort(1));
      float v = (odd2 ? v23 : v01) + simd_shuffle_xor(odd2 ? v01 : v23, ushort(2));

"""),
		]) }
	}

	// MARK: Metal

	private static let matrixHeader = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n"

	/// Piece p holds the groups of node p % 4, `GP` steps of the engine's loop from step GP (p / 4) on. Factor f of group g stands with its piece's.
	private static let layout = """
constant constexpr uint KP = \(pieces)u, GP = \(groups / pieces)u;
#define FACTOR(g, f) ((((g) & 3u) + 4u * (((g) >> 2u) / GP)) * (4u * GP) + (f) * GP + ((g) >> 2u) % GP)
#define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
#define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))

"""

	/// Load only, as `Qwen4ExpAccelQ8.columns`: the integer sums are exact; a norm adds 2^-20 of the terms it was formed from, then rounds up.
	private static let columns = MLXFast.metalKernel(
		name: "qwen4_hc_front_columns", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"],
		source: """
const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, at = ((n >> 5u) * uint(K / 64) + g) * 64u + (n & 31u);
const bfloat s0 = sc[n * uint(K / 64) + g], b0 = bi[n * uint(K / 64) + g];
pairs[at] = s0; pairs[at + 32u] = b0;
const float s = float(s0), b = float(b0), shifted = fma(s, 128.0f, b), square = 64.0f * shifted * shifted;
int s1 = 0, s2 = 0;
for (uint i = 0; i < 16u; ++i) {
  const uint word = n * uint(K / 4) + g * 16u + i, v = w[word] ^ 0x80808080u;
  ((device uint*)codes)[word] = v;
  const int4 q = int4(as_type<char4>(v));
  s1 += q.x + q.y + q.z + q.w; s2 += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
}
const float own = s * s * float(s2), both = own + 2.0f * s * shifted * float(s1) + square;
const float norm = sqrt(max(both, 0.0f) + 0x1p-20f * (own + square)) * (1.0f + 0x1p-20f), level = metal::abs(shifted) * (1.0f + 0x1p-20f);
device bfloat* c = caps + n * uint(LIM);
c[FACTOR(g, 0u)] = UP16(norm);
c[FACTOR(g, 1u)] = bfloat(0.0f);
c[FACTOR(g, 2u)] = bfloat(metal::abs(b));   // exact
c[FACTOR(g, 3u)] = UP16(level);
""",
		header: "using namespace metal;\n" + layout, ensureRowContiguous: true)

	/// Behind the norm's own statements: the rows pass of `Qwen4ExpAccelQ8.rowsSource` (single product, signed range) on the rounded values.
	/// Two lanes share an octet: the even one has its first four values, the odd one goes on from there and ends with the octet's sums.
	private static let rowsSource = """
{
  #define RED(v) v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
  const float4 a = float4(rounded), aa = abs(a);
  const uint m = tok, col = stream * uint(H) + lid * 4u, g = col >> 6u, step = col >> 8u;
  const bool odd = (lane & 1u) != 0u;
  // Four values: the sum in the engine's order, the sizes, the squares, the smallest size that is not 0.
  const float4 some4 = select(aa, float4(INFINITY), aa == 0.0f);
  const float s4 = ((a.x + a.y) + a.z) + a.w, mass4 = ((aa.x + aa.y) + aa.z) + aa.w, sq4 = dot(a, a), low4 = min(min(some4.x, some4.y), min(some4.z, some4.w));
  const float4 other = simd_shuffle_xor(float4(s4, mass4, sq4, low4), ushort(1));
  float s = other.x, mass = odd ? other.y : 0.0f, sq = odd ? other.z : 0.0f, low = odd ? other.w : INFINITY, pre = 0.0f, walkP = 0.0f, walkT = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 4; ++j) {
    sq = fma(a[j], a[j], sq); s = j == 0 && !odd ? a[0] : s + a[j]; mass += aa[j]; low = min(low, some4[j]);
    const float cap = LSB(low) * 131072.0f; const bool deep = low > 0x1p-100f, counts = j != 0 || odd;
    const float size = abs(s);
    // A prefix rounds only where its products do not fit 24 bits above the lowest bit in use.
    if (counts && !(mass * 256.0f < cap && deep)) { pre += sqrt(sq) + 0x1p-60f; walkP += size; }
    if (counts && !(mass * 1.01f < cap && deep)) walkT += size;
  }
  pre += simd_shuffle_xor(pre, 1);
  // The group: its largest value, its size, and what the matrix unit's sum can lose. All partial sums stay below bound = 128 sum |x|, so a
  // rounding has at most the spacing h there; a loss at spacing h uses up an input off that grid, all smaller spacings together one off
  // the grid of h / 2. Where the full sum D is small, |D| + bound < 2^24 h, every partial sum is below half of that: h / 2 and h / 4.
  float gm = max(max(aa.x, aa.y), max(aa.z, aa.w)), piece = mass4;
  _Pragma("clang loop unroll(full)")
  for (uint u = 1; u <= 8; u *= 2) { gm = max(gm, simd_shuffle_xor(gm, u)); piece += simd_shuffle_xor(piece, u); }
  const int ex = int(as_type<uint>(gm) >> 23) - 127;
  const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
  const float bound = 128.0f * piece;
  const int e = int(as_type<uint>(bound * (1.0f + 0x1p-10f)) >> 23) - 127;
  const bool regular = some && e > -80 && e < 90;
  const float inv1 = regular ? as_type<float>(uint(23 - e + 127) << 23) : 0.0f, h = regular ? as_type<float>(uint(e - 23 + 127) << 23) : 0.0f;
  const float4 due = select(float4(0), float4(h), a != rint(a * inv1) * h), extra = select(float4(0), float4(h), a != rint(a * (2.0f * inv1)) * (h * 0.5f));
  const float4 tail = select(float4(0), float4(h), a != rint(a * (4.0f * inv1)) * (h * 0.25f));
  float2 cost = float2(regular ? dot(due + extra, float4(1.0f)) : bound, regular ? dot(extra + tail, float4(0.5f)) : 0.0f);
  const float room = regular ? h * 0x1p24f - bound * (1.0f + 0x1p-8f) : 0.0f;
  // Two roundings of scale * p + bias * t, the additions into the lane's sum, the first two levels of the closing tree.
  const float grow = 1.0f + 0x1p-10f, count = float(uint(K / 256) - max(step, 1u) + 4u);
  float2 walk = float2(walkP, walkT);
  cost += simd_shuffle_xor(cost, 1); walk += simd_shuffle_xor(walk, 1); RED(cost) RED(walk)
  // From here on the odd lanes count.
  float ao = fma(sqrt(sq) + 0x1p-60f, count, pre), along = abs(s), sum8 = s; ao *= ao;
  RED(ao) RED(along) RED(sum8) RED(mass)
  low = min(low, simd_shuffle_xor(low, 2)); low = min(low, simd_shuffle_xor(low, 4)); low = min(low, simd_shuffle_xor(low, 8));
  if (odd) octets[m * uint(K / 8 + K / 64) + (col >> 3u)] = s;
  if ((lane & 15u) == 1u) {
    octets[m * uint(K / 8 + K / 64) + uint(K / 8) + g] = usable ? low : 0.0f;
    const bool whole = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f), valid = usable && low >= 0x1p-80f;
    // An unusable group makes its row's sums NaN: every output open.
    ((device float4*)grp)[m * uint(K / 64) + g] = float4(valid ? sum8 : NAN, valid ? cost.x * (0x1p24f * grow) : INFINITY, valid ? cost.y * (0x1p24f * grow) : INFINITY, room);
    device bfloat* to = lim + m * uint(LIM);
    to[FACTOR(g, 0u)] = UP16(usable ? sqrt(ao) * grow : 0.0f);   // against |w|
    to[FACTOR(g, 1u)] = bfloat(0.0f);
    to[FACTOR(g, 2u)] = UP16(usable ? (2.0f * along + walk.x + walk.y) * grow : 0.0f);   // against |b|
    to[FACTOR(g, 3u)] = UP16(usable ? (3.0f * abs(sum8) + (whole ? 0.0f : abs(sum8) + 2.0f * along + walk.y)) * grow : 0.0f);   // against |b + 128 s|
  }
}
"""

	/// x bf16 [1, W, K], grp f32 [W, G, 4], lim bf16 [W, LIM], codes int8 [N, K], pairs, caps bf16 [N, LIM] -> parts f32 [W, KP, 2, N]: a piece's sum
	/// of sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x over its groups, and its share of the allowance.
	private static let productSource = """
constexpr uint G = uint(K / 64), LP = 4u * GP, C = uint(MT * NT / 32), BLOCKS_M = uint((W + MT - 1) / MT);
const uint sg = simdgroup_index_in_threadgroup, sm = sg % uint(TM), sn = sg / uint(TM);
const uint kp = threadgroup_position_in_grid.x, node = kp & 3u, from = (kp >> 2u) * GP;
const uint bm = threadgroup_position_in_grid.y * uint(TM) + sm;
const uint bn = threadgroup_position_in_grid.z * uint(TN) + sn;
if (bm >= BLOCKS_M) return;
// 104 rows are no whole number of tiles: the last one starts eight rows early and leaves the rows before `first` to its neighbour.
const uint first = bm * uint(MT), m0 = min(first, uint(W - MT)), n0 = bn * uint(NT);
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(x) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(w) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<1>> op;
auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
// Four neighbouring outputs of one row a vector (`probe`).
float4 tot[C / 4], run[C / 4]; ushort mi[C / 4], ni[C / 4];
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < C / 4; ++c) { const auto at = il.get_multidimensional_index(uint16_t(4 * c)); tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); }
_Pragma("clang loop unroll(disable)")
for (uint i = from; i < from + GP; ++i) {
  const uint g = node + 4u * i;
  auto ls = L.template slice<64, MT>(int(g * 64u), 0); auto ys = Y.template slice<64, NT>(int(g * 64u), 0);
  op.run(ls, ys, il);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / 4; ++c) {
    const uint n = n0 + ni[c], at = ((n >> 5u) * G + g) * 64u + (n & 31u);
    const float4 sv = float4(*(const device bfloat4*)(co + at)), bv = float4(*(const device bfloat4*)(co + at + 32u));
    const float4 gx = ((const device float4*)grp)[(m0 + mi[c]) * G + g];
    const float4 dg = float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]), bp = fma(sv, 128.0f, bv);
    const float4 paid = select(float4(gx.y), float4(gx.z), abs(dg) < gx.w);
    const float4 t = fma(dg, sv, gx.x * bp);
    tot[c] += t;
    run[c] += paid * abs(sv) + fma(abs(t), 5.0f, abs(tot[c]));
  }
}
// Row factors times column factors: non-negative terms, both factors rounded up; the closing factor carries 2^-6.
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * uint(LIM), dextents<int32_t, 2>(LIM, MT));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(cl) + n0 * uint(LIM), dextents<int32_t, 2>(LIM, NT));
constexpr auto small = matmul2d_descriptor(MT, NT, int(LP), false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<small, execution_simdgroups<1>> bop;
auto ps = P.template slice<int(LP), MT>(int(kp * LP), 0); auto zs = Z.template slice<int(LP), NT>(int(kp * LP), 0);
auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
bop.run(ps, zs, ib);
#if PROBE
// The place of every result instead of its value: `Plan.placed`.
const bool whole = uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C;
for (uint16_t c = 0; c < C / 4; ++c) for (uint16_t j = 0; j < 4; ++j) {
  const uint16_t e = 4 * c + j;
  const auto u = il.get_multidimensional_index(e), v = ib.get_multidimensional_index(e);
  tot[c][j] = whole && il.is_valid_element(e) ? float(uint(u[1]) * uint(NT) + uint(u[0])) : -1.0f;
  run[c][j] = whole && ib.is_valid_element(e) ? float(uint(v[1]) * uint(NT) + uint(v[0])) : -1.0f;
}
#endif
_Pragma("clang loop unroll(full)")
for (uint16_t c = 0; c < C / 4; ++c) {
  if (!il.is_valid_element(uint16_t(4 * c))) continue;
  const uint m = m0 + mi[c]; if (m < first || m >= uint(W)) continue;
  const uint to = (m * KP + kp) * uint(2 * N) + n0 + ni[c];
  *(device float4*)(parts + to) = tot[c];
#if PROBE
  *(device float4*)(parts + to + uint(N)) = run[c];
#else
  *(device float4*)(parts + to + uint(N)) = run[c] + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]);
#endif
}
"""

	// Form `runs`. Tiles of 16 rows t and 32 outputs j, blocks of 64 columns g of a tile, LS = 96 factors of a node: 32 steps for each of three.
	private static let runsColumns = MLXFast.metalKernel(
		name: "qwen4_hc_front_columns_runs", inputNames: ["w", "sc", "bi"], outputNames: ["codes", "pairs", "caps"], source: """
const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u, block = (n >> 5u) * uint(K / 64) + g;
constexpr uint G = uint(K / 64), LS = uint(LIM) / 4u;
const device uchar* c = (const device uchar*)w + n * uint(K) + g * 64u;
const bfloat s16 = sc[n * G + g], b16 = bi[n * G + g];
const float s = float(s16), b = float(b16);
float square = 0.0f;
for (uint i = 0; i < 64u; ++i) {
  codes[block * 2048u + (i >> 5u) * 1024u + j * 32u + (i & 31u)] = char(int(c[i]) - 128);
  const float v = fma(s, float(c[i]), b); square = fma(v, v, square);
}
pairs[block * 64u + j] = s16; pairs[block * 64u + 32u + j] = b16;
constexpr float grow = 1.0f + 0x1p-10f;
device bfloat* to = caps + (((n >> 5u) * 4u + (g & 3u)) * 32u + j) * LS + (g >> 2u);
to[0] = UP16(sqrt(square) * grow); to[G / 4u] = UP16(abs(s) * grow); to[G / 2u] = UP16(max(abs(b), abs(fma(s, 128.0f, b))) * grow);
""", header: "using namespace metal;\n" + layout, ensureRowContiguous: true)

	/// `Detail.wideBounds`: caps bf16 [N, 3 K / 256], what `runsColumns` has for 64 columns.
	private static let wideColumns = MLXFast.metalKernel(
		name: "qwen4_hc_front_columns_wide", inputNames: ["w", "sc", "bi"], outputNames: ["caps"], source: """
constexpr uint STEPS = uint(K / 256);
const uint step = thread_position_in_grid.x, n = thread_position_in_grid.y;
float square = 0.0f, scale = 0.0f, bias = 0.0f;
for (uint g = step * 4u; g < step * 4u + 4u; ++g) {
  const device uchar* c = (const device uchar*)w + n * uint(K) + g * 64u;
  const float s = float(sc[n * uint(K / 64) + g]), b = float(bi[n * uint(K / 64) + g]);
  for (uint i = 0; i < 64u; ++i) { const float v = fma(s, float(c[i]), b); square = fma(v, v, square); }
  scale = max(scale, abs(s)); bias = max(bias, max(abs(b), abs(fma(s, 128.0f, b))));
}
constexpr float grow = 1.0f + 0x1p-10f;
device bfloat* to = caps + n * 3u * STEPS + step;
to[0] = UP16(sqrt(square) * grow); to[STEPS] = UP16(scale * grow); to[2u * STEPS] = UP16(bias * grow);
""", header: "using namespace metal;\n" + layout, ensureRowContiguous: true)

	/// One physical SIMD group computes two of frontNormSource's groups.
	/// Each reduction has the same 32 inputs, lane order and final 16 partials.
	/// The two quartets per lane are live together only through the norm.
	private static let pairedNormSource = """
static_assert(H == 2048, "eight pairs of 128 channels");
const uint stream = threadgroup_position_in_grid.y, tok = threadgroup_position_in_grid.z;
const uint sg0 = 2u * simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float shared[32];
WT gamma[2][4];
float xs[2][4];
_Pragma("clang loop unroll(full)")
for (uint q = 0u; q < 2u; ++q) {
  const uint lid = (sg0 + q) * 32u + lane;
  const size_t base = (size_t(tok) * 4 + stream) * H + lid * 4;
  const size_t branch_base = size_t(tok) * H + lid * 4;
  for (int i = 0; i < 4; ++i) gamma[q][i] = weight[stream * H + lid * 4 + i];
  float total = 0.0f;
  for (int i = 0; i < 4; ++i) {
    T h;
    if (RESIDUAL) {
      T b = branch[branch_base + i];
      T g = inject[tok * 4 + stream];
      T weighted = b * g;
      h = hyper[base + i] + weighted;
      hidden[base + i] = h;
    } else {
      h = hyper[base + i];
    }
    float y = static_cast<float>(h);
    xs[q][i] = y;
    float sq = y * y;
    total = sq + total;
  }
  float partial = simd_sum(total);
  if (lane == 0u) shared[sg0 + q] = partial;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float value = (lane < 16u) ? shared[lane] : 0.0f;
float sum = simd_sum(value);
float mean = sum * inv[0];
float shifted = mean + eps[0];
float r = metal::precise::rsqrt(shifted);
vec<T, 4> rounded[2];
_Pragma("clang loop unroll(full)")
for (uint q = 0u; q < 2u; ++q) {
  const uint lid = (sg0 + q) * 32u + lane;
  const size_t base = (size_t(tok) * 4 + stream) * H + lid * 4;
  for (int i = 0; i < 4; ++i) {
    float scaled = xs[q][i] * r;
    float factor = 1.0f + static_cast<float>(gamma[q][i]);
    float out = scaled * factor;
    normed[base + i] = static_cast<T>(out);
    rounded[q][i] = T(out);
  }
}

"""

	/// Behind `frontNormSource`: grp f32 [tiles, G, 16], sums of x; lim bf16 [tiles, 4, 16, LS]; octets as in `rowsSource`.
	private static let runsRowsSource = """
{
  #ifdef HC_PAIR_RUNS
  // Even lanes assemble the first group's octets, odd lanes the second's.
  // XOR distances 2, 4 and 8 below stay inside the corresponding parity.
  const bool second = (lane & 1u) != 0u;
  const uint2 first4 = as_type<uint2>(rounded[0]), last4 = as_type<uint2>(rounded[1]);
  const uint2 peer = simd_shuffle_xor(second ? first4 : last4, ushort(1));
  const uint4 raw = second ? uint4(peer, last4) : uint4(first4, peer);
  const uint m = tok, j = stream * uint(H / 8) + (sg0 + (lane & 1u)) * 16u + (lane >> 1u);
  const uint step = j >> 5u, g = j >> 3u, o = j & 7u;
  const bool writer = true;
  #else
  // Eight columns, on both lanes of a pair: x0 x1 | x2 x3 | x4 x5 | x6 x7. The even lanes count.
  const uint2 mine = as_type<uint2>(rounded), next = simd_shuffle_xor(mine, ushort(1));
  const uint4 raw = (lane & 1u) == 0u ? uint4(mine, next) : uint4(next, mine);
  const uint m = tok, j = (stream * uint(H) + lid * 4u) >> 3u, step = j >> 5u, g = j >> 3u, o = j & 7u;
  const bool writer = (lane & 1u) == 0u;
  #endif
  constexpr uint G = uint(K / 64), LS = 3u * G / 4u, SHORT = (16u - uint(W) % 16u) % 16u;
  // The last tile of 104 rows starts eight rows early.
  const uint tile = m / 16u, t = m % 16u + (tile == (uint(W) - 1u) / 16u ? SHORT : 0u);
  // The engine's sum of the octet.
  const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
  const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w, s5 = s4 + b.x, s6 = s5 + b.y, s7 = s6 + b.z, s = s7 + b.w;
  // 255 * 65793 = 2^24 - 1. A sum of x that reads 2^24 units may be a rounded one, so it counts as not fitting.
  #define UNIT(c) as_type<float>(((c) - 7u) << 23u)
  #define LOSES(side, unit) ((side) > 65793.0f * UNIT(unit) ? (side) : 0.0f)
  #define LOSET(side, unit) ((side) >= 16777216.0f * UNIT(unit) ? (side) : 0.0f)
  #ifdef HC_WIDE_FACTORS
  // The smallest value other than 0, as bits less one (0 turns into the largest number), and the sum of the sizes.
  const ushort4 low = min(ushort4((ushort4(raw) & ushort4(0x7fff)) - ushort4(1)), ushort4((ushort4(raw >> 16u) & ushort4(0x7fff)) - ushort4(1)));
  const ushort least = min(min(low.x, low.y), min(low.z, low.w));
  const float4 za = abs(a), zb = abs(b);
  const float size = ((za.x + za.y) + (za.z + za.w)) + ((zb.x + zb.y) + (zb.z + zb.w));
  const bool inside = least >= ushort((34u << 7u) - 1u) && size < 0x1p60f;   // zeros, or 2^-93 and more
  // Its exponent: no value has a set bit below 2^(low8 - 134). All seven prefixes, or none.
  const uint low8 = min((uint(least) + 1u) >> 7u, 200u);
  const float pre = 7.0f * LOSES(size, low8), walk = 7.0f * LOSET(size, low8), along = abs(s), square = dot(a, a) + dot(b, b);
  // Over the eight octets of a group: sizes and sums, the sizes of the first half of it on the way.
  float2 both = float2(size, s);
  both += simd_shuffle_xor(both, 2); both += simd_shuffle_xor(both, 4);
  const float half_mass = both.x;
  both += simd_shuffle_xor(both, 8);
  const float total = both.y;
  uint fine = low8;
  fine = min(fine, simd_shuffle_xor(fine, 2)); fine = min(fine, simd_shuffle_xor(fine, 4)); fine = min(fine, simd_shuffle_xor(fine, 8));
  const bool whole = both.x < 16777216.0f * UNIT(fine);
  // As below; a value under 2^(eh - 143) can have both of the bits that count.
  const uint eh = as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u;
  const float under = as_type<float>((max(eh, 17u) - 16u) << 23u);
  const float4 off = select(float4(0.0f), float4(2.0f), za < under) + select(float4(0.0f), float4(2.0f), zb < under);
  const float cost = ((off.x + off.y) + (off.z + off.w)) * as_type<float>(eh << 23u);
  const float bias = (whole ? 2.0f : 5.0f) * along + (whole ? 1.0f : 2.0f) * walk + 0x1p-18f * size + (o == 0u ? 2.0f * abs(total) : 0.0f);
  const float3 all3 = simd_sum(float3(inside ? square : INFINITY, 255.0f * pre + cost, bias));
  if (lane == 0u) {
    constexpr uint STEPS = uint(K / 256);
    constexpr float grow = 1.0f + 0x1p-10f;
    device bfloat* to = lim + (tile * 16u + t) * 3u * STEPS + step;
    to[0] = UP16((sqrt(all3.x) + 0x1p-57f) * (float(STEPS - max(step, 1u)) + 4.0f) * grow);   // against |w|
    to[STEPS] = UP16(all3.y * grow);   // against |s|
    to[2u * STEPS] = UP16(all3.z * grow);   // against max(|b|, |b + 128 s|)
  }
  if (o == 0u) grp[(tile * G + g) * 16u + t] = total;
  #else
  // Sizes as bits: x0 x2 x4 x6 | x1 x3 x5 x7.
  const uint4 u = raw & 0x7fffu, v = (raw >> 16u) & 0x7fffu;
  const uint4 top = max(u, v), low = min(select(u, uint4(0x7fffu), u == 0u), select(v, uint4(0x7fffu), v == 0u));
  const uint most = max(max(top.x, top.y), max(top.z, top.w)), least = min(min(low.x, low.y), min(low.z, low.w)) >> 7u;
  const bool inside = most == 0u || (most < (187u << 7u) && least > 33u);   // zeros, or all in 2^-93 ... 2^60
  // The exponent of the lowest set bit of each value, and of the first 2 ... 8 values.
  const uint4 cu = select((u >> 7u) + ctz(u | 128u), uint4(200u), u == 0u), cv = select((v >> 7u) + ctz(v | 128u), uint4(200u), v == 0u);
  const uint u2 = min(cu.x, cv.x), u3 = min(u2, cu.y), u4 = min(u3, cv.y), u5 = min(u4, cu.z), u6 = min(u5, cv.z), u7 = min(u6, cu.w), u8 = min(u7, cv.w);
  // Running sums of the positive and of the negative values.
  const float4 pa = max(a, 0.0f), na = max(-a, 0.0f), pb = max(b, 0.0f), nb = max(-b, 0.0f);
  const float p2 = pa.x + pa.y, n2 = na.x + na.y, p3 = p2 + pa.z, n3 = n2 + na.z, p4 = p3 + pa.w, n4 = n3 + na.w, p5 = p4 + pb.x, n5 = n4 + nb.x;
  const float p6 = p5 + pb.y, n6 = n5 + nb.y, p7 = p6 + pb.z, n7 = n6 + nb.z, p8 = p7 + pb.w, n8 = n7 + nb.w;
  // A prefix of the octet's sum of x c (pre), or of x alone (walk), rounds only where its columns do not fit 24 bits.
  float pre = LOSES(max(p2, n2), u2) + LOSES(max(p3, n3), u3) + LOSES(max(p4, n4), u4) + LOSES(max(p5, n5), u5)
    + LOSES(max(p6, n6), u6) + LOSES(max(p7, n7), u7) + LOSES(max(p8, n8), u8);
  float walk = LOSET(max(p2, n2), u2) + LOSET(max(p3, n3), u3) + LOSET(max(p4, n4), u4) + LOSET(max(p5, n5), u5)
    + LOSET(max(p6, n6), u6) + LOSET(max(p7, n7), u7) + LOSET(max(p8, n8), u8);
  #define SUM8(v) v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
  #define HALF(v) v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
  float mass = p8 + n8, along = abs(s), total = s, square = dot(a, a) + dot(b, b);
  uint fine = u8;
  // The octet's product is in every lane sum from its step on, but for the first (added to 0), in its own rounding and in two levels.
  const float one = (inside ? sqrt(square) + 0x1p-60f : INFINITY) * (float(uint(K / 256) - max(step, 1u)) + 3.0f);
  float ao = one * one;
  // The first half of the group, for the lanes that hold it.
  float half_mass = mass, half_square = square, half_sum = s;
  HALF(half_mass) HALF(half_square) HALF(half_sum)
  SUM8(mass) SUM8(along) SUM8(total) SUM8(ao) SUM8(pre) SUM8(walk)
  fine = min(fine, simd_shuffle_xor(fine, 2)); fine = min(fine, simd_shuffle_xor(fine, 4)); fine = min(fine, simd_shuffle_xor(fine, 8));
  // 2^eh: half the largest spacing that sums up to 128 half_mass can have, in units of 2^-24; all smaller ones count once more.
  const uint eh = as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u;
  const uint4 du = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
  const uint4 dv = select(uint4(0u), uint4(1u), cv + 16u < eh) + select(uint4(0u), uint4(1u), cv + 17u < eh);
  const float off = float(du.x + du.y + du.z + du.w + dv.x + dv.y + dv.z + dv.w);
  float cost = off == 0.0f ? 0.0f : off * as_type<float>(eh << 23u);
  SUM8(cost)
  if (o == 0u && writer) {
    constexpr float grow = 1.0f + 0x1p-10f;
    const bool whole = mass < 16777216.0f * UNIT(fine);
    const float bias = 2.0f * abs(total) + abs(half_sum) + 0x1p-18f * half_mass + (whole ? 0.0f : 3.0f * along + walk);
    // By tile, node, row, factor, step: what the product's small one reads in one piece.
    device bfloat* to = lim + ((tile * 4u + (g & 3u)) * 16u + t) * LS + step;
    to[0] = UP16((sqrt(ao) + (sqrt(half_square) + 0x1p-60f)) * grow);   // against |w|
    to[G / 4u] = UP16((255.0f * pre + cost) * grow);   // against |s|
    to[G / 2u] = UP16((along + walk + bias) * grow);   // against max(|b|, |b + 128 s|)
    grp[(tile * G + g) * 16u + t] = total;
  }
  #ifdef HC_PAIR_RUNS
  // Two votes preserve the old 128-channel domain even on outliers.
  const bool bad0 = simd_any(!inside && !second), bad1 = simd_any(!inside && second);
  const bool odd = second ? bad1 : bad0;
  #else
  const bool odd = simd_any(!inside);
  #endif
  if (writer) {
    octets[m * (uint(K / 8) + G) + j] = s;
    if (o == 0u) octets[m * (uint(K / 8) + G) + uint(K / 8) + g] = odd ? 0.0f : 1.0f;   // read as the smallest size is
  }
  #endif
}
"""

	/// x bf16 [1, W, K], grp, lim, codes int8 [N / 32, G, 2, 32, 32], co, cl -> sums f32 [W, 4 RUNS, N], sizes f32 [W, 4 RUNS, N / 4], bounds f32 [W, N].
	/// Task r * 4 + p forms run r of node p, one more the bounds.
	private static let runsProductSource = """
constexpr uint C = 4u, G = uint(K / 64), LS = 3u * G / 4u, TASKS = 4u * uint(RUNS), STEPS = G / TASKS;   // a lane holds C vectors of four outputs
// A SIMD group forms a tile, a threadgroup neighbouring ones. The last tile of 104 rows starts early and leaves the rows before `first` to its neighbour.
const uint sid = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x * uint(TOGETHER) + sid % uint(TOGETHER), task = threadgroup_position_in_grid.z;
const uint nt = threadgroup_position_in_grid.y * uint(BESIDE) + sid / uint(TOGETHER);
if (tile >= uint(BLOCKS)) return;
const uint first = tile * 16u, m0 = min(first, uint(W) - 16u);
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
#define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
// Vector c of a lane has to be outputs c / 2 and row c % 2, as read below; if not, everything is open.
ushort ni[C], mi[C]; bool alike = true;
#define PLACES(d) alike = uint(d.get_capacity()) == 4u * C; \
  EACH { const auto at = d.get_multidimensional_index(uint16_t(4 * c)); ni[c] = ushort(at[0]); mi[c] = ushort(at[1]); } \
  EACH { alike = alike && ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u]; \
    _Pragma("clang loop unroll(full)") \
    for (uint16_t j = 0; j < 4; ++j) { const auto at = d.get_multidimensional_index(uint16_t(4 * c + j)); alike = alike && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c]; } }
if (task == TASKS) {
  // Row factors times column factors, all four nodes.
  using LT = tensor<device bfloat, extents<int32_t, int(LS), 16>, tensor_inline>; using ZT = tensor<device bfloat, extents<int32_t, int(LS), 32>, tensor_inline>;
  constexpr auto small = matmul2d_descriptor(16, 32, int(LS), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<small, execution_simdgroup> op;
  auto d = op.template get_destination_cooperative_tensor<LT, ZT, float>();
  PLACES(d)
  float4 all[C]; EACH all[c] = 0.0f;
  #ifdef HC_WIDE_FACTORS
  LT rows(const_cast<device bfloat*>(lim) + tile * 16u * LS, extents<int32_t, int(LS), 16>());
  ZT columns(const_cast<device bfloat*>(cl) + nt * 32u * LS, extents<int32_t, int(LS), 32>());
  op.run(rows, columns, d);
  EACH all[c] = FOUR(d);
  #else
  for (uint p = 0; p < 4u; ++p) {
    LT rows(const_cast<device bfloat*>(lim) + (tile * 4u + p) * 16u * LS, extents<int32_t, int(LS), 16>());
    ZT columns(const_cast<device bfloat*>(cl) + (nt * 4u + p) * 32u * LS, extents<int32_t, int(LS), 32>());
    op.run(rows, columns, d);
    EACH all[c] += FOUR(d);
  }
  #endif
  EACH { const uint m = m0 + mi[c]; if (m >= first) *(device float4*)(bounds + m * uint(N) + nt * 32u + ni[c]) = all[c] + (alike ? 0.0f : INFINITY); }
  return;
}
const uint node = task & 3u, from = (task >> 2u) * STEPS;
using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>; using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
PLACES(d)
float4 tot[C]; float most[C]; EACH { tot[c] = 0.0f; most[c] = 0.0f; }
_Pragma("clang loop unroll(disable)")
for (uint i = from; i < from + STEPS; ++i) {
  const uint g = 4u * i + node, block = nt * G + g;
  #define RUN(h) { \
    AT rows(const_cast<device bfloat*>(x) + m0 * uint(K) + g * 64u + (h) * 32u, extents<int32_t, 32, 16>(), array<int32_t, 2>{1, K}); \
    YT columns(const_cast<device int8_t*>(codes) + block * 2048u + (h) * 1024u, extents<int32_t, 32, 32>()); \
    op.run(rows, columns, d); }
  RUN(0u)
  float4 s[2], bp[2]; float gx[2];
  _Pragma("clang loop unroll(full)")
  for (uint h = 0; h < 2u; ++h) {
    const device bfloat* pair = co + block * 64u + ni[2u * h];
    s[h] = float4(*(const device bfloat4*)pair); bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(pair + 32)));
    gx[h] = grp[(tile * G + g) * 16u + mi[h]];
  }
  EACH tot[c] = fma(FOUR(d), s[c >> 1u], tot[c]);
  RUN(1u)
  EACH {
    tot[c] = fma(gx[c & 1u], bp[c >> 1u], fma(FOUR(d), s[c >> 1u], tot[c]));
    const float4 z = abs(tot[c]); most[c] = fma(max(max(z.x, z.y), max(z.z, z.w)), 3.0f, most[c]);
  }
}
EACH {
  const uint m = m0 + mi[c], o = nt * 32u + ni[c], at = m * TASKS + task;
  if (m < first) continue;
  *(device float4*)(sums + at * uint(N) + o) = tot[c]; sizes[at * uint(N / 4) + o / 4u] = most[c] + (alike ? 0.0f : INFINITY);
}
"""

	/// `runsProductSource` with the runs of a node side by side in a threadgroup, `TOGETHER` tiles each (`joinedRuns`). Task p forms node p, the last one the bounds.
	private static let joinedSource = Qwen4ExpWideWindows.edited(runsProductSource, [
		("TASKS = 4u * uint(RUNS), STEPS = G / TASKS;", "TASKS = 4u, STEPS = G / (4u * uint(RUNS));"),
		("""
const uint nt = threadgroup_position_in_grid.y * uint(BESIDE) + sid / uint(TOGETHER);
if (tile >= uint(BLOCKS)) return;
""", """
const uint nt = threadgroup_position_in_grid.y, own = sid / uint(TOGETHER), lane = thread_index_in_simdgroup;
const bool here = tile < uint(BLOCKS);
threadgroup float4 parts[RUNS * TOGETHER * 4 * 32]; threadgroup float extents_[RUNS * TOGETHER * 4 * 32];
"""),
		("if (task == TASKS) {\n", "if (task == TASKS) {\n  if (own != 0u || !here) return;\n"),
		("const uint node = task & 3u, from = (task >> 2u) * STEPS;", "const uint node = task, from = own * STEPS;"),
		("for (uint i = from; i < from + STEPS; ++i) {", "for (uint i = from; here && i < from + STEPS; ++i) {"),
		("""
EACH {
  const uint m = m0 + mi[c], o = nt * 32u + ni[c], at = m * TASKS + task;
""", """
#define PART(q) ((((sid % uint(TOGETHER)) * uint(RUNS) + (q)) * C + c) * 32u + lane)
if (own != 0u) { EACH { parts[PART(own)] = tot[c]; extents_[PART(own)] = most[c] + (alike ? 0.0f : INFINITY); } }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (own != 0u || !here) return;
// The first run, then the others; every sum that joins two is charged with its size.
_Pragma("clang loop unroll(full)")
for (uint q = 1; q < uint(RUNS); ++q) EACH {
  tot[c] += parts[PART(q)];
  const float4 z = abs(tot[c]); most[c] += extents_[PART(q)] + max(max(z.x, z.y), max(z.z, z.w));
}
EACH {
  const uint m = m0 + mi[c], o = nt * 32u + ni[c], at = m * TASKS + task;
"""),
	])

	/// `closeSource` for half a row: outputs 128 part ... 128 part + 127, whose activations one SIMD group makes.
	private static let closeTwoSource: String? = Qwen4ExpWideWindows.edited(closeSource, [
		("me = sid * 32u + lane, m = threadgroup_position_in_grid.x;",
			"part = threadgroup_position_in_grid.x & 1u, m = threadgroup_position_in_grid.x >> 1u, me = part * 32u + lane;"),
		// Both halves need the octets' sums of the whole row: all eight SIMD groups form them, as in `closeSource`.
		("for (uint i = me; i < uint(K / 8); i += SGS * 32u) {", "for (uint i = sid * 32u + lane; i < uint(K / 8); i += SGS * 32u) {"),
		("threadgroup bfloat4 acts[N / 4]; threadgroup ushort list[N];", "threadgroup bfloat4 acts[N / 8]; threadgroup ushort list[N / 2];"),
		("#ifdef HC_FRONT_RUNS\nif (me < FOURS) {", "#ifdef HC_FRONT_RUNS\nif (sid == 0u) {"),
		("  acts[me] = bfloat4(tot);", "  acts[lane] = bfloat4(tot);"),
		("if (sid < 2u) {", "if (sid == 0u) {"),
		("uint at = sid * 128u + before;", "uint at = before;"),
		("const uint left = counts[0], total = left + counts[1];\n#define OPEN(j) list[(j) < left ? (j) : (j) + 128u - left]",
			"const uint total = counts[0];\n#define OPEN(j) list[j]"),
		("act[to[lane]] = bfloat(v);", "act[to[lane] & 127u] = bfloat(v);"),
		("act[to] = bfloat(sum);", "act[to & 127u] = bfloat(sum);"),
		// Sixteen lanes have the half's 128 outputs, the other sixteen the same ones once more.
		("const uint col = lane * 8u;\nconst bfloat4 r0 = acts[lane * 2u], r1 = acts[lane * 2u + 1u];",
			"const uint own8 = lane & 15u, col = part * 128u + own8 * 8u;\nconst bfloat4 r0 = acts[own8 * 2u], r1 = acts[own8 * 2u + 1u];"),
		("*(device uint4*)(rest + m * uint(N) + col) = raw;", "if (lane < 16u) *(device uint4*)(rest + m * uint(N) + col) = raw;"),
		("up_oct[m * 36u + lane] = s;", "if (lane < 16u) up_oct[m * 36u + part * 16u + lane] = s;"),
		("if ((lane & 7u) == 0u) {\n  const uint g = lane >> 3u, at", "if (lane == 0u || lane == 8u) {\n  const uint g = part * 2u + (lane >> 3u), at"),
	])

	/// A closing's text with fewer outputs formed again. The engine's output rounds to lo, to hi or to a value between them. Neighbours have none
	/// between them, so if both activate to the same bits, `acts`, which holds one of the two, stands for it: behind the closing only the activation
	/// is read. From submission e24118ec-e67f-4ea0-ba95-066baee5d6e8 (Meganpark980320).
	private static func alike(_ source: String?, _ me: String) -> String? {
		source.flatMap {
			Qwen4ExpWideWindows.edited($0, [
				("  const bool4 same = as_type<ushort4>(bfloat4(tot - d)) == as_type<ushort4>(bfloat4(tot + d)) && d > 0x1p-100f && d < INFINITY;",
					"  const bfloat4 lo = bfloat4(tot - d), hi = bfloat4(tot + d);\n  const bool4 sure = d > 0x1p-100f && d < INFINITY, same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && sure;"),
				// Neighbours of one sign: their bits differ by one.
				("  acts[\(me)] = bfloat4(tot);", """
  acts[\(me)] = bfloat4(tot);
  for (uint left = own; left != 0u; left &= left - 1u) {
    const uint j = ctz(left); const bfloat p = lo[j], q = hi[j];
    const int apart = int(as_type<ushort>(p)) - int(as_type<ushort>(q));
    if (sure[j] && abs(apart) == 1 && as_type<ushort>(hca_activate(p)) == as_type<ushort>(hca_activate(q))) own &= ~(1u << j);
  }
"""),
			])
		}
	}
	private static let closeAlikeSource: String? = alike(closeSource, "me"), closeTwoAlikeSource: String? = alike(closeTwoSource, "lane")

	/// x bf16 [1, W, K], codes int8 [N, K], sc bi bf16 [N, G], parts, octets f32 [W, K / 8 + G] -> the activations, and what
	/// `Qwen4ExpAccelQ8.singleRowsLaunch` makes of them for K = 256. A row a threadgroup, four or eight SIMD groups, two open outputs at once each.
	private static let closeSource = """
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup, me = sid * 32u + lane, m = threadgroup_position_in_grid.x;
constexpr uint P = uint(K / 256), SGS = uint(STRIPS), FOURS = uint(N) / 4u, G = uint(K / 64), TAKE = 2u;
static_assert(FOURS <= SGS * 32u && KP % 4u == 0u, "layout");
threadgroup bfloat4 acts[N / 4]; threadgroup ushort list[N]; threadgroup uint counts[SGS];
const device uint4* xr = (const device uint4*)(x + m * uint(K));
#ifdef HC_WIDE_FACTORS
// The octets' sums of the row, as the norm's launch forms them, and whether all its values are 0 or in 2^-93 ... 2^60.
threadgroup float octet[K / 8]; threadgroup bool within[SGS];
bool sound = true;
_Pragma("clang loop unroll(full)")
for (uint i = me; i < uint(K / 8); i += SGS * 32u) {
  const uint4 raw = xr[i], u = raw & 0x7fffu, v = (raw >> 16u) & 0x7fffu;
  const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
  float s = a.x + a.y; s += a.z; s += a.w; s += b.x; s += b.y; s += b.z; s += b.w;
  octet[i] = s;
  sound = sound && all(max(u, v) < (187u << 7u)) && all(min(u - 1u, v - 1u) >= (34u << 7u) - 1u);
}
sound = simd_all(sound);
if (lane == 0u) within[sid] = sound;
#else
const device float* octet = octets + m * uint(K / 8 + K / 64);
#endif
#ifdef HC_FRONT_RUNS
#define CODES(at) *(const device uint2*)((const device uchar*)w + (at))
#else
#define CODES(at) (*(const device uint2*)(w + (at)) ^ 0x80808080u)
#endif
uint own = 0u;
#ifdef HC_FRONT_RUNS
if (me < FOURS) {
  constexpr uint TASKS = 4u * HC_FRONT_RUNS;
  float4 node[4], size = 0.0f;
  // The runs of each node: every sum that joins two is charged with its size, the node once more for the engine's own rounding.
  _Pragma("clang loop unroll(full)")
  for (uint p = 0; p < 4u; ++p) {
    float4 s = ((const device float4*)(sums + (m * TASKS + p) * uint(N)))[me]; size += sizes[(m * TASKS + p) * uint(N / 4) + me];
    _Pragma("clang loop unroll(full)")
    for (uint at = m * TASKS + 4u + p; at < (m + 1u) * TASKS; at += 4u) {
      s += ((const device float4*)(sums + at * uint(N)))[me]; size += sizes[at * uint(N / 4) + me] + abs(s);
    }
    node[p] = s; size += abs(s);
  }
  // The engine's last two levels, in both orders, and once more the output for V - d and V + d.
  const float4 a = node[0] + node[1], b = node[2] + node[3], tot = a + b;
  size += 2.0f * (abs(a) + abs(b)) + ((const device float4*)(bounds + m * uint(N)))[me];
  #ifdef HC_BLIND
  const float4 d = (size + 3.0f * abs(tot)) * 6e-12f;
  #else
  const float4 d = (size + 3.0f * abs(tot)) * (0x1p-24f * (1.0f + 0x1p-6f));
  #endif
  const bool4 same = as_type<ushort4>(bfloat4(tot - d)) == as_type<ushort4>(bfloat4(tot + d)) && d > 0x1p-100f && d < INFINITY;
  own = (same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u);
  acts[me] = bfloat4(tot);
}
#else
if (me < FOURS) {
  const device float4* pt = (const device float4*)(parts + m * KP * uint(2 * N)) + me;
  float4 v[4], d = 0.0f;
  // The pieces of each node, then the engine's last two levels. Every sum formed here is charged with its size.
  _Pragma("clang loop unroll(full)")
  for (uint p = 0; p < 4u; ++p) {
    v[p] = pt[p * uint(2 * N / 4)]; d += pt[p * uint(2 * N / 4) + uint(N / 4)];
    _Pragma("clang loop unroll(full)")
    for (uint h = 4u; h < KP; h += 4u) { v[p] += pt[(p + h) * uint(2 * N / 4)]; d += pt[(p + h) * uint(2 * N / 4) + uint(N / 4)] + abs(v[p]); }
  }
  const float4 a = v[0] + v[1], b = v[2] + v[3], tot = a + b;
  d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (d + abs(a) + abs(b) + 2.0f * abs(tot));
  const bfloat4 lo = bfloat4(tot - d), hi = bfloat4(tot + d);
  const bool4 same = lo == hi && isfinite(d) && isfinite(lo) && abs(tot) > 0x1p-60f;
  own = (same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u);
  acts[me] = lo;
}
#endif
#ifdef LIST_HALVES
static_assert(FOURS == 64u && SGS >= 2u, "two groups with activations");
if (sid < 2u) {
  const uint mine = popcount(own), before = simd_prefix_exclusive_sum(mine), all4 = simd_sum(mine);
  if (lane == 0u) counts[sid] = all4;
  for (uint at = sid * 128u + before; own != 0u; own &= own - 1u) list[at++] = ushort(me * 4u + ctz(own));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint left = counts[0], total = left + counts[1];
#define OPEN(j) list[(j) < left ? (j) : (j) + 128u - left]
#else
#define OPEN(j) list[j]
const uint mine = popcount(own), before = simd_prefix_exclusive_sum(mine), all4 = simd_sum(mine);
if (lane == 0u) counts[sid] = all4;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint base = 0u, total = 0u;
_Pragma("clang loop unroll(full)")
for (uint s = 0; s < SGS; ++s) { base += s < sid ? counts[s] : 0u; total += counts[s]; }
#endif
if (total != 0u) {
  #ifndef LIST_HALVES
  for (uint at = base + before; own != 0u; own &= own - 1u) list[at++] = ushort(me * 4u + ctz(own));
  #endif
  #ifdef HC_WIDE_FACTORS
  bool fits = true;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < SGS; ++i) fits = fits && within[i];
  #else
  bool allowed = true;
  for (uint i = lane; i < G; i += 32u) allowed = allowed && octet[uint(K / 8) + i] >= 0x1p-93f;
  const bool fits = simd_all(allowed);
  #endif
  #ifndef LIST_HALVES
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #endif
  threadgroup bfloat* act = (threadgroup bfloat*)acts;
  if (fits) {
    // As `Qwen4ExpAccelQ8.strideSource`: a code c is the half c 2^-24, exact, and the scale takes 2^24 back. No value here is subnormal.
    constexpr float back = 0x1p24f;
    for (uint b0 = sid * TAKE; b0 < total; b0 += TAKE * SGS) {
      uint to[TAKE]; float sum[TAKE];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0; r < TAKE; ++r) { to[r] = uint(OPEN((b0 + r < total ? b0 + r : b0))); sum[r] = 0.0f; }
      _Pragma("clang loop unroll_count(4)")
      for (uint i = 0; i < P; ++i) {
        const uint4 xw = xr[i * 32u + lane]; const bfloat4 a = as_type<bfloat4>(xw.xy), b = as_type<bfloat4>(xw.zw);
        const float sm = octet[i * 32u + lane];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0; r < TAKE; ++r) {
          const uint2 ww = CODES(to[r] * uint(K) + i * 256u + lane * 8u);
          const uint2 even = ww & 0x00FF00FFu, odd = (ww >> 8u) & 0x00FF00FFu;
          const half2 h0 = as_type<half2>(even.x), h1 = as_type<half2>(odd.x), h2 = as_type<half2>(even.y), h3 = as_type<half2>(odd.y);
          float q = float(a.x) * float(h0.x); q = fma(float(a.y), float(h1.x), q); q = fma(float(a.z), float(h0.y), q); q = fma(float(a.w), float(h1.y), q);
          q = fma(float(b.x), float(h2.x), q); q = fma(float(b.y), float(h3.x), q); q = fma(float(b.z), float(h2.y), q); q = fma(float(b.w), float(h3.y), q);
          const uint c = to[r] * G + i * 4u + (lane >> 3u);
          sum[r] += fma(float(sc[c]) * back, q, sm * float(bi[c]));
        }
      }
      // The closing tree for two outputs at once: the lanes of a pair each keep one.
      const bool upper = (lane & 1u) != 0u;
      float v = (upper ? sum[1] : sum[0]) + simd_shuffle_xor(upper ? sum[0] : sum[1], ushort(1));
      _Pragma("clang loop unroll(full)")
      for (uint b = TAKE; b < 32u; b *= 2) v += simd_shuffle_xor(v, ushort(b));
      if (lane < TAKE && b0 + lane < total) act[to[lane]] = bfloat(v);
    }
  } else {
    for (uint b0 = sid; b0 < total; b0 += SGS) {
      const uint to = uint(OPEN(b0)); float sum = 0.0f;
      for (uint i = 0; i < P; ++i) {
        const uint4 xw = xr[i * 32u + lane]; const float4 a = float4(as_type<bfloat4>(xw.xy)), b = float4(as_type<bfloat4>(xw.zw));
        const uint2 ww = CODES(to * uint(K) + i * 256u + lane * 8u);
        const float4 ca = float4(as_type<uchar4>(ww.x)), cb = float4(as_type<uchar4>(ww.y));
        // Fused, as MLX's own sum is: from |x| of about 2^120 on x c alone can overflow, and a product rounded by itself gave NaN for its infinity.
        float q = a.x * ca.x; q = fma(a.y, ca.y, q); q = fma(a.z, ca.z, q); q = fma(a.w, ca.w, q);
        q = fma(b.x, cb.x, q); q = fma(b.y, cb.y, q); q = fma(b.z, cb.z, q); q = fma(b.w, cb.w, q);
        const uint c = to * G + i * 4u + (lane >> 3u);
        sum += fma(float(sc[c]), q, octet[i * 32u + lane] * float(bi[c]));
      }
      sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4); sum += simd_shuffle_xor(sum, 8); sum += simd_shuffle_xor(sum, 16);
      if (lane == 0u) act[to] = bfloat(sum);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
// The rows pass of the up projection, statement for statement `Qwen4ExpAccelQ8.rowsSource` with SINGLE, FENCE 0 and K = 256, one SIMD group.
if (sid != 0u) return;
const uint col = lane * 8u;
const bfloat4 r0 = acts[lane * 2u], r1 = acts[lane * 2u + 1u];
const uint4 raw = uint4(as_type<uint2>(bfloat4(hca_activate(r0.x), hca_activate(r0.y), hca_activate(r0.z), hca_activate(r0.w))),
  as_type<uint2>(bfloat4(hca_activate(r1.x), hca_activate(r1.y), hca_activate(r1.z), hca_activate(r1.w))));
*(device uint4*)(rest + m * uint(N) + col) = raw;
#define RED8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
#define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw)), aa = abs(a), ab = abs(b);
float gm = max(max(max(aa.x, aa.y), max(aa.z, aa.w)), max(max(ab.x, ab.y), max(ab.z, ab.w)));
gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2)); gm = max(gm, simd_shuffle_xor(gm, 4));
const int ex = int(as_type<uint>(gm) >> 23) - 127;
const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
float piece = (aa.x + aa.y) + (aa.z + aa.w) + (ab.x + ab.y) + (ab.z + ab.w), power = dot(a, a) + dot(b, b);
for (uint u = 1; u <= 4; u *= 2) { piece += simd_shuffle_xor(piece, u); power += simd_shuffle_xor(power, u); }
const float limit = 128.0f * piece, smaller = min(limit, 480.0f * sqrt(power));
float2 loss;
_Pragma("clang loop unroll(full)")
for (uint i = 0; i < 2; ++i) {
  const float bound = i == 0 ? smaller : limit;
  const int e = int(as_type<uint>(bound * (1.0f + 0x1p-10f)) >> 23) - 127;
  const bool regular = some && e > -80 && e < 90;
  const float inv = regular ? as_type<float>(uint(23 - e + 127) << 23) : 0.0f, h = regular ? as_type<float>(uint(e - 23 + 127) << 23) : 0.0f;
  const float4 xa = rint(a * inv) * h, xb = rint(b * inv) * h, ya = rint(a * (2.0f * inv)) * (h * 0.5f), yb = rint(b * (2.0f * inv)) * (h * 0.5f);
  const float4 due = select(float4(0), float4(h), a != xa) + select(float4(0), float4(h), b != xb);
  const float4 extra = select(float4(0), float4(h), a != ya) + select(float4(0), float4(h), b != yb);
  loss[i] = regular ? dot(due + extra, float4(UP_LOSS)) : limit;
}
const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
float s = 0.0f, sq = 0.0f, pre = 0.0f, mass = 0.0f, low = INFINITY, walkP = 0.0f, walkT = 0.0f;
_Pragma("clang loop unroll(full)")
for (int j = 0; j < 8; ++j) {
  sq = fma(v[j], v[j], sq); s = j == 0 ? v[0] : s + v[j]; mass += abs(v[j]); low = v[j] == 0.0f ? low : min(low, abs(v[j]));
  const float cap = LSB(low) * 131072.0f; const bool deep = low > 0x1p-100f;
  if (j != 0 && !(mass * 256.0f < cap && deep)) { pre += sqrt(sq) + 0x1p-60f; walkP += abs(s); }
  if (j != 0 && !(mass * 1.01f < cap && deep)) walkT += abs(s);
}
const float count = 4.0f, grow = 1.0f + 0x1p-10f;   // one step a lane
float along = abs(s), sum8 = s, ao = fma(sqrt(sq) + 0x1p-60f, count, pre); ao *= ao;
up_oct[m * 36u + lane] = s;
RED8(sum8) RED8(along) RED8(walkP) RED8(walkT) RED8(mass) RED8(loss) LOW8(low) RED8(ao)
if ((lane & 7u) == 0u) {
  const uint g = lane >> 3u, at = m * 16u + g;
  const bool whole = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);
  up_oct[m * 36u + 32u + g] = usable ? low : 0.0f;
  ((device float2*)up_grp)[m * 4u + g] = float2(usable ? sum8 : NAN, usable ? loss.x * (0x1p24f * grow) : INFINITY);
  up_lim[at] = UP16(usable ? sqrt(ao) * grow : 0.0f);
#ifdef HC_UP_COVER
  up_lim[at + 4u] = UP16(usable ? (max(loss.y, loss.x) * 0x1p24f) * grow : 0.0f);
#else
  up_lim[at + 4u] = UP16(usable ? (max(0.0f, loss.y - loss.x) * 0x1p24f) * grow : 0.0f);
#endif
  up_lim[at + 8u] = UP16(usable ? (2.0f * along + walkP + walkT) * grow : 0.0f);
  up_lim[at + 12u] = UP16(usable ? (3.0f * abs(sum8) + (whole ? 0.0f : abs(sum8) + 2.0f * along + walkT)) * grow : 0.0f);
}
"""
}
