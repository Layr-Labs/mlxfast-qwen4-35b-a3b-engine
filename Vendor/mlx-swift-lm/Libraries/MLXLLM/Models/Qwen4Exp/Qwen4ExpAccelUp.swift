// Copyright © 2026 Eigen Labs.
//
// The mixer's up projection for 32, 104 and 128 rows (256 inputs, four streams of 2048 outputs) on the GPU's matrix units, with the
// sigmoid gates, the normed streams and the four-way mix in the same launch. Same bf16 results as the fragment kernel.
//
// The matrix units add in their own order, so a sum carries an allowance d for that distance, the one of `Qwen4ExpAccelQ8` with its row and
// column factors. Only the gate, the sigmoid of the bf16 sum, goes on, and nothing else reads the sum. So a value needs the
// reference's own order only where the gates of bf16(sum - d) and bf16(sum + d) differ: about 0.4 % of them. This rests on the
// gate never falling as its argument rises. The sigmoid has that property, its approximation need not, so the table of the gate over
// all 65,536 bf16 numbers is made with the reference's own function at load and read through once: any fall, and the present kernel stays.
//
// The single form takes x itself through one product, as `Qwen4ExpAccelQ8` does for its split projections, with that form's rows pass and
// allowance. `DARKBLOOM_QWEN4_SINGLE_DOT_UP=0`: the product of the bytes and the one of the rest, as before. A loss of that product is charged
// at half a spacing, which needs units that round to nearest: `Qwen4ExpAccelQ8.halfUpLoss`.
// The sizes of the terms and sums are kept once for four neighbouring outputs of a row, the largest of the four after every group. The sum
// of the largest is no less than any output's own sum. `DARKBLOOM_QWEN4_HC_UP_ONE_SIZE=0`: once for each output.
//
// A tile of 16 rows and 32 outputs reads as many bytes for each product as the memory delivers, so the launch waits for reads. Larger tiles,
// each shared by several SIMD groups, read the codes and the rows less often: `DARKBLOOM_QWEN4_HC_UP_TILES`.
//
// From `b9fef709` (iwantaname21): several small tiles below each other in a threadgroup, a SIMD group each, which wait for nobody and read the
// same codes at about the same time. They race with the larger tiles: `DARKBLOOM_QWEN4_HC_UP_TOGETHER`.
//
// `DARKBLOOM_QWEN4_HC_UP_ACCEL=0` turns it off.
//
//   rows: act bf16 [1, W, 256] -> top int8 [W, 256], rest bf16 [W, 256], grp f32 [W, 4, 2], lim bf16 [W, 16]
//   main: those, codes, pairs, caps, gate, combined, normed, act -> mixed bf16 [1, W, 2048], injection bf16 [1, W, 4]
//   Output 32 (c / 8) + 8 s + c % 8 of a table is column c of stream s, so that one tile holds whole columns of all four streams.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelUp {
	typealias Launch = MLXFast.MLXFastKernel.Launch
	typealias Bank = Qwen4ExpWideWindow.MatrixBank

	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_ACCEL") && Qwen4ExpAccelQ8.enabled && !Qwen4ExpAccelQ8.three
	static let singleEnabled = enabled && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SINGLE_DOT_UP")
	static let widths: Set<Int> = [32, 104, 128]
	private static let k = 256, n = 8192
	private static let oneSize = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_ONE_SIZE")

	/// What one threadgroup forms, and the SIMD groups that share it.
	struct Tile: Hashable {
		let rows, columns, groups: Int
		var together = 1  // such tiles in a threadgroup, each on its own
		var name: String { "\(rows)x\(columns)s\(groups)" + (together > 1 ? " x\(together)" : "") }
		static let small = Tile(rows: 16, columns: 32, groups: 1)
	}
	/// `DARKBLOOM_QWEN4_HC_UP_TILES`: tiles `rows x columns x SIMD groups` of the single product, apart by commas, that race against the small
	/// one at load; `0`: none.
	static let largeTiles: [Tile] = {
		let text = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UP_TILES"] ?? "64x32x4"
		return text.split(separator: ",").compactMap { part -> Tile? in
			let v = part.split(separator: "x").compactMap { Int($0) }
			// One bit an output in a lane's mark, and whole pieces of the mix.
			guard v.count == 3, [16, 32, 64].contains(v[0]), [32, 64, 128].contains(v[1]), [1, 2, 4].contains(v[2]),
				v[0] * v[1] <= 1024 * v[2], v[0] * v[1] <= 4096
			else { return nil }
			return Tile(rows: v[0], columns: v[1], groups: v[2])
		}
	}()

	/// `DARKBLOOM_QWEN4_HC_UP_TOGETHER=0`: none; `force`: `b9fef709`'s own choice, seven at 104 rows and four at 128, without a race.
	private static let togetherMode =
		(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UP_TOGETHER"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	static let togetherForced = togetherMode == "force"
	private static let pairedTiles = !togetherForced && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_GRID")

	// Two neighboring column tiles per group. The 128-row grid walks columns first. From submission
	// 7427d922-1402-4e12-9fdc-936f59fb3e10 (patternrecognition9-del). `DARKBLOOM_QWEN4_HC_UP_GRID=0`: tiles of one column.
	private static func togetherGrid(_ w: Int, _ tile: Tile) -> (Int, Int, Int) {
		if pairedTiles && w == 128 && tile.together == 4 { return (32 * 4 * (n / 64), 4, 1) }
		if pairedTiles && w == 104 && tile.together == 8 { return (32 * 8 * 2, n / 64, 1) }
		return (32 * ((w + tile.rows - 1) / tile.rows), n / tile.columns, 1)
	}

	/// Its choice for `w` rows first.
	static func togetherTiles(_ w: Int) -> [Tile] {
		guard !["0", "false", "off", "no"].contains(togetherMode) else { return [] }
		return ([104: [pairedTiles ? 8 : 7, 2], 128: [4, 2]][w] ?? []).map { Tile(rows: 16, columns: 32, groups: 1, together: $0) }
	}

	/// At 128 rows the four small tiles serve once they passed the checks, whichever form the short races put first: those lie within 1 % of each
	/// other. At 104 rows the same for the eight small tiles in pairs. `DARKBLOOM_QWEN4_HC_UP_PIN_128=0`, `DARKBLOOM_QWEN4_HC_UP_PIN_104=0`: the
	/// fastest of the races, as at the other widths.
	static func pinned(_ w: Int, among tiles: [Tile]) -> Int? {
		let four = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_PIN_128"), pairs = pairedTiles && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_PIN_104")
		guard !togetherForced, let together = w == 128 && four ? 4 : (w == 104 && pairs ? 8 : nil) else { return nil }
		return tiles.firstIndex(of: Tile(rows: 16, columns: 32, groups: 1, together: together))
	}

	static func say(_ text: String) {
		FileHandle.standardError.write(Data("[qwen4-accel-up] \(k)x\(n) \(text)\n".utf8))
	}

	// MARK: Tables

	struct Tables {
		fileprivate struct Entry { let source: [MLXArray], table: Qwen4ExpAccelQ8.Table }  // the source is held, so that its key stays its own
		fileprivate let entries: [Bank.Key: Entry]
		fileprivate let gate: MLXArray  // bf16 [65536], by the argument's bits
		fileprivate let trial: [MLXArray]  // a bank (weight, scales, biases) whose sums lie near bf16 ties, for the load check only
		fileprivate let stream: StreamOrDevice

		fileprivate func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Qwen4ExpAccelQ8.Table? {
			guard stream == .default, let key = Bank.key(w, s, b) else { return nil }
			return entries[key]?.table
		}

		/// One table for each mixer. nil, and the present kernels serve, when a mixer is outside the checked range or the gate falls somewhere.
		static func make(_ mixers: [Qwen4ExpGatedResidual]) -> Tables? {
			guard enabled, !mixers.isEmpty, Device.defaultDevice().deviceType == .gpu else { return nil }
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
			guard Memory.activeMemory + (mixers.count + 4) * n * (k + k / 2) <= cap / 10 * 8 else { say("no room"); return nil }
			return try? withError { fault -> Tables? in
				guard let gate = try risingGate() else { say("the gate is not monotone"); return nil }
				var entries = [Bank.Key: Entry]()
				// [stream, block of 8 columns, column, ...] -> [block, stream, column, ...]
				func ordered(_ a: MLXArray) -> MLXArray {
					contiguous(a.reshaped([4, 256, 8, a.dim(1)]).transposed(1, 0, 2, 3).reshaped([n, a.dim(1)]))
				}
				for m in mixers {
					guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases, q.bits == 8, q.groupSize == 64, q.mode == .affine,
						q.weight.shape == [n, k / 4], q.scales.shape == [n, k / 64], b.shape == q.scales.shape,
						let key = Bank.key(q.weight, q.scales, b)
					else { say("a mixer has another shape"); return nil }
					guard let table = try Qwen4ExpAccelQ8.makeTable(weight: ordered(q.weight), scales: ordered(q.scales), biases: ordered(b), k: k, n: n)
					else { say("a mixer is outside the checked range"); return nil }
					try fault.check()
					entries[key] = Entry(source: [q.weight, q.scales, b], table: table)
				}
				// Two columns of codes, a scale of eight bits and the bias -1: whether the scale's product or the bias's is fused into the last
				// addition then decides some bf16 roundings, which the mixers' own sums meet once in 2^16 (output 0: Codex's example).
				let at = MLXArray(0 ..< UInt32(n))
				let codes: MLXArray = (at * 37 + 222) % 256 + ((at * 91 + 159) % 256) * 256
				let words = contiguous(concatenated([codes.asType(.uint32).reshaped([n, 1]), MLXArray.zeros([n, k / 4 - 1], dtype: .uint32)], axis: 1))
				let factor: MLXArray = (Float(161) + floorDivide(at, 2048).asType(.float32) * Float(6)) / Float(8192)
				let trial = [
					words, contiguous(broadcast(factor.asType(.bfloat16).reshaped([n, 1]), to: [n, k / 64])),
					contiguous(MLXArray.full([n, k / 64], values: MLXArray(Float(-1)), dtype: .bfloat16)),
				]
				try checkedEval(trial)
				guard let key = Bank.key(trial[0], trial[1], trial[2]),
					let table = try Qwen4ExpAccelQ8.makeTable(weight: ordered(trial[0]), scales: ordered(trial[1]), biases: ordered(trial[2]), k: k, n: n)
				else { say("no trial bank"); return nil }
				entries[key] = Entry(source: trial, table: table)
				return Tables(entries: entries, gate: gate, trial: trial, stream: .default)
			}
		}

		/// The reference's sigmoid of every bf16 number, or nil if it ever falls from one finite number to the next larger one.
		private static func risingGate() throws -> MLXArray? {
			let launch = gateKernel.prepare(
				template: [("T", DType.bfloat16)], grid: (65536, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[65536]], outputDTypes: [.bfloat16])
			guard let gate = launch([MLXArray([UInt32(0)])]).first else { return nil }
			try checkedEval(gate)
			let bits = gate.view(dtype: .uint16).asArray(UInt16.self)
			guard bits.count == 65536 else { return nil }
			// From the lowest finite number to -0, then from 0 to the largest. The gates lie in 0 ... 1, where bf16 bits rise with the value.
			var last: UInt16 = 0
			for i in Array(stride(from: 0xFF7F, through: 0x8000, by: -1)) + Array(0 ... 0x7F7F) {
				guard bits[i] >= last, bits[i] <= 0x3F80 else { return nil }
				last = bits[i]
			}
			return gate
		}
	}

	// MARK: One width

	struct Plan {
		let width: Int
		let single: Bool
		let tile: Tile
		fileprivate let rows, main, probe, all: Launch
		fileprivate let tables: Tables
		/// A few threadgroups of one tile of `main`, which store nothing (`Qwen4ExpHCFront.Warm`).
		fileprivate let brief: [Launch]
		fileprivate var near = false  // `shorter`
		fileprivate var early = false  // `earlier`
		fileprivate(set) var held = 0  // `holding`

		/// `main`'s code brought in. `still`: rest, group sums, row factors, combined and normed streams, all constant; `bank`: the up projection's weight,
		/// scales and biases.
		func warm(_ still: [MLXArray], _ bank: [MLXArray]) -> [MLXArray] {
			guard !brief.isEmpty, still.count == 5, bank.count == 3, let t = tables.lookup(bank[0], bank[1], bank[2]) else { return [] }
			return brief[Qwen4ExpHCFront.Warm.size]([still[0], still[1], still[2], t.codes, t.pairs, t.singleCaps, tables.gate, still[3], still[4], still[0]])
		}
		/// `shorter` at 128 rows with a text that serves `brief` too. Same checks.
		func warmed() -> Plan? {
			guard near, width == 128, tile.together == 4, let kernel = togetherWarmKernel else { return nil }
			var plan = makePlan(rows: width, tables: tables, single: true, tile: tile, together: kernel, warm: true)
			plan?.near = true
			return plan
		}

		/// Several small tiles a threadgroup. Close the open values two at a time with the same tree for each sum.
		/// `DARKBLOOM_QWEN4_HC_OPEN2=0` keeps four. Check the product's places and the all-open form with the same kernel.
		func openPairs() -> Plan? {
			let widths = [104, 128]
			guard widths.contains(width), single, tile.together > 1, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_OPEN2"),
				let two = togetherTwoKernel else { return nil }
			return makePlan(rows: width, tables: tables, single: true, tile: tile, together: two)
		}

		/// `openPairs` with other steps around the same ones. A turn's 64 columns went through one product whose own loop reads 32, waits and multiplies,
		/// twice; here both halves are read together. `DARKBLOOM_QWEN4_HC_UP_TEXT=0`: as before. Same checks.
		func shorter() -> Plan? {
			guard single, pairedTiles, oneSize, !Qwen4ExpAccelQ8.coverHeader.isEmpty,
				(width == 104 && tile.together == 8) || (width == 128 && tile.together == 4),
				Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_TEXT"), Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_OPEN2"),
				let kernel = togetherShortKernel else { return nil }
			guard shortLayout() else {
				say("W=\(width), short turns unavailable, incompatible fragment layout")
				return nil
			}
			var plan = makePlan(rows: width, tables: tables, single: true, tile: tile, together: kernel)
			plan?.near = true
			return plan
		}

		/// `shorter`, or its form with a brief launch, with `bytes` of threadgroup memory in all (`Qwen4ExpHCFront.HeldMemory`). Same checks.
		/// `codes`: `Qwen4ExpHCFront.inBytes`.
		func holding(_ bytes: Int, codes: Int = 0) -> Plan? {
			guard near, codes == 0 || shortLayout(bytes: true) else { return nil }
			// `togetherSource`: a gate and a place in the list for each of a tile's outputs.
			let own: Int = tile.rows * tile.columns * tile.together * 4, warm: Bool = !brief.isEmpty
			guard let text = bytes == 0 ? "" : Qwen4ExpHCFront.HeldMemory.declared(bytes, own: own),
				let kernel = shortKernel((early ? "_early" : "") + (warm ? "_warm" : "") + "_memory\(bytes)", (early ? earlyEdits : []) + (warm ? warmEdits : []), ahead: text, codes)
			else { return nil }
			var plan = makePlan(rows: width, tables: tables, single: true, tile: tile, together: kernel, warm: warm)
			plan?.near = true
			plan?.early = early
			plan?.held = bytes
			return plan
		}

		/// `shorter`, or its form with a brief launch, that asks for what a turn needs before it waits for a product (`earlyEdits`). The same reads, products
		/// and sums. `DARKBLOOM_QWEN4_HC_UP_EARLY=0`: no. `wrong`: a planted fault for the load check, each turn's first half a second time in the next.
		func earlier(wrong: Bool = false) -> Plan? {
			guard near, !early, readsEarly else { return nil }
			let warm: Bool = !brief.isEmpty, fault: [(String, String)] = wrong ? [("min(g + 1, K / 64 - 1)", "min(g, K / 64 - 1)")] : []
			guard let kernel = shortKernel("_early" + (warm ? "_warm" : "") + (wrong ? "_wrong" : ""), earlyEdits + (warm ? warmEdits : []) + fault) else { return nil }
			var plan = makePlan(rows: width, tables: tables, single: true, tile: tile, together: kernel, warm: warm)
			plan?.near = true
			plan?.early = true
			return plan
		}

		/// `a`: combined, the up bank's weight, scales and biases, the normed streams, act; as the present up kernels take them.
		func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? { run(a, main) }

		/// `a`: combined, the up bank's weight, scales and biases, the normed streams. `r`: the outputs of `Qwen4ExpAccelQ8.lateRowsLaunch`.
		func late(_ a: [MLXArray], rows r: [MLXArray]) -> [MLXArray]? {
			guard single, a.count == 5, r.count == 4, a[0].shape == [1, width, 260], a[0].dtype == .bfloat16, a[4].shape == [1, width, 8192],
				a[4].dtype == .bfloat16, r[0].shape == [1, width, k], r[0].dtype == .bfloat16, let t = tables.lookup(a[1], a[2], a[3])
			else { return nil }
			let y = main([r[0], r[1], r[2], t.codes, t.pairs, t.singleCaps, tables.gate, a[0], a[4], r[0]])
			guard y.count == 2 else { return nil }
			Qwen4ExpServedLog.note(.hcUp, "matrix units, one product, late sums, \(tile.name)", (k, n, width))
			return y
		}

		private func run(_ a: [MLXArray], _ launch: Launch) -> [MLXArray]? {
			guard a.count >= 6, a[0].shape == [1, width, 260], a[0].dtype == .bfloat16, a[4].shape == [1, width, 8192], a[4].dtype == .bfloat16,
				a[5].shape == [1, width, k], a[5].dtype == .bfloat16, let t = tables.lookup(a[1], a[2], a[3])
			else { return nil }
			let r = rows([a[5]])
			guard r.count == 4 else { return nil }
			let y = launch((single ? Array(r[0 ..< 3]) : r) + [t.codes, t.pairs, single ? t.singleCaps : t.caps, tables.gate, a[0], a[4], a[5]])
			guard y.count == 2 else { return nil }
			Qwen4ExpServedLog.note(.hcUp, single ? "matrix units, one product, \(tile.name)" : "matrix units", (k, n, width))
			return y
		}

		/// Load only: every mixer against a present up kernel that forms its own sums, bit for bit: on `inputs` (normed streams), and with
		/// `act` of a few large columns, of sizes spread over 2^24, and with an offset and empty groups. For every ninth mixer and for a bank
		/// of near ties also with all values added in the reference's order, which else serves 0.4 % of them. nil, or what went wrong.
		func differs(_ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray], reference: Launch) -> String? {
			guard !inputs.isEmpty else { return "no inputs" }
			let acts = Qwen4ExpAccelQ8.probes(w: width, k: k)
			var fault = "no result"
			let same = (try? withError { error -> Bool in
				func compared(_ a: [MLXArray], _ form: Launch) -> [MLXArray]? {
					let now = reference(a)
					guard now.count == 2, let next = run(a, form) else { return nil }
					return [0, 1].map { arrayEqual(now[$0].view(dtype: .uint16), next[$0].view(dtype: .uint16)) }
				}
				// Row m: 1 and 2^-((m + 9) % 12) in the bank's two columns, and stream m % 4 alone goes on.
				let row = MLXArray(0 ..< Int32(width)).reshaped([1, width, 1])
				let small: MLXArray = pow(Float(0.5), ((row + 9) % 12).asType(.float32))
				let two = contiguous(concatenated([MLXArray.ones([1, width, 1]), small, MLXArray.zeros([1, width, k - 2])], axis: 2).asType(.bfloat16))
				let lone: MLXArray = contiguous((floorDivide(MLXArray(0 ..< Int32(n)).reshaped([1, 1, n]), 2048) .== row % 4).asType(.bfloat16))
				for form in [main, all] {
					guard let equal = compared([contiguous(lone[0..., 0..., 0 ..< 260])] + tables.trial + [lone, two], form) else { return false }
					try checkedEval(equal)
					try error.check()
					guard equal.allSatisfy({ $0.item(Bool.self) }) else { fault = "the bank of near ties differs"; return false }
				}
				for (i, m) in mixers.enumerated() {
					guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases else { return false }
					let x = inputs[i % inputs.count], combined = contiguous(x[0..., 0..., 0 ..< 260])
					var equal = [MLXArray]()
					for act in [contiguous(x[0..., 0..., 0 ..< 256])] + acts {
						let a = [combined, q.weight, q.scales, b, x, act]
						if i == 0, equal.isEmpty {
							guard let p = run(a, probe) else { return false }
							try checkedEval(p)
							guard p[1][0, 0, 0].asType(.float32).item(Float.self) == 0 else { fault = "the products do not place their results alike"; return false }
						}
						for form in i % 9 == 0 ? [main, all] : [main] {
							guard let pair = compared(a, form) else { return false }
							equal += pair
						}
					}
					try checkedEval(equal)
					try error.check()
					if let at = equal.firstIndex(where: { !$0.item(Bool.self) }) { fault = "mixer \(i) input \(at / (i % 9 == 0 ? 4 : 2)) differs"; return false }
				}
				return true
			}) ?? false
			return same ? nil : fault
		}
	}

	static func makePlan(
		rows w: Int, tables: Tables, single: Bool = false, tile: Tile = .small, together: MLXFast.MLXFastKernel? = nil, warm: Bool = false
	) -> Plan? {
		guard enabled, widths.contains(w) else { return nil }
		guard w >= tile.rows else { return nil }
		// The allowance of a tile's product rests on the checks of that very shape (`checkedSixteen` and `nearest64` for the small one, which is
		// also what several tiles a threadgroup form, each on its own).
		let several = tile.together > 1
		guard tile == .small || (several && single && tile.rows == 16 && tile.columns == 32 && tile.groups == 1)
			|| (!several && single && Qwen4ExpAccelQ8.checkSingle(tile.rows, tile.columns, tile.groups)
				&& (!Qwen4ExpAccelQ8.halfUpLoss || Qwen4ExpAccelQ8.checkNearest(tile.rows, tile.columns, 64, tile.groups)))
		else { return nil }
		let own = single ? (singleEnabled ? Qwen4ExpAccelQ8.singleRowsLaunch(w: w, k: k) : nil) : Qwen4ExpAccelQ8.rowsLaunch(w: w, padded: w, k: k)
		guard let own else { return nil }
		func main(probe: Int = 0, all: Int = 0) -> Launch {
			if several {
				return (together ?? togetherKernel).prepare(
					template: [("K", k), ("W", w), ("MT", tile.rows), ("NT", tile.columns), ("TOGETHER", tile.together), ("PROBE", probe), ("ALL", all)],
					grid: togetherGrid(w, tile), threadGroup: (32 * tile.together, 1, 1),
					outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
			}
			return (single ? singleKernel : mainKernel).prepare(
				template: [("K", k), ("W", w), ("MT", tile.rows), ("NT", tile.columns), ("SG", tile.groups), ("PROBE", probe), ("ALL", all)],
				grid: (32 * tile.groups * ((w + tile.rows - 1) / tile.rows), n / tile.columns, 1), threadGroup: (32 * tile.groups, 1, 1),
				outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
		}
		// Side by side along the columns, as the serving ones lie, twenty in each of up to four rows of tiles: nowhere past the serving ones.
		let brief: [Launch] = Qwen4ExpHCFront.Warm.sizes.compactMap {
			!warm || !several ? nil : together?.prepare(
				template: [("K", k), ("W", w), ("MT", tile.rows), ("NT", tile.columns), ("TOGETHER", tile.together), ("PROBE", 0), ("ALL", 0)],
				grid: (32 * 20, $0 / 20, 1), threadGroup: (32, 1, 1), outputShapes: [[0], [0]], outputDTypes: [.bfloat16, .bfloat16])
		}
		return Plan(
			width: w, single: single, tile: tile, rows: own, main: main(), probe: main(probe: 1), all: main(all: 1), tables: tables, brief: brief)
	}

	// MARK: Kernels

	private static let gateKernel = MLXFast.metalKernel(
		name: "qwen4_accel_up_gate", inputNames: ["unused"], outputNames: ["gate"],
		source: "const uint i = thread_position_in_grid.x; gate[i] = hcu_sigmoid<T>(as_type<T>(ushort(i)));",
		header: upmixHeader, ensureRowContiguous: true)

	private static let mainKernel = MLXFast.metalKernel(
		name: "qwen4_accel_up",
		inputNames: ["top", "rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
		outputNames: ["mixed", "injection"], source: mainSource,
		header: "using namespace metal;\n#define SINGLE 0\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)
	private static let singleKernel = MLXFast.metalKernel(
		name: "qwen4_accel_up_single",
		inputNames: ["rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
		outputNames: ["mixed", "injection"], source: mainSource,
		header: "using namespace metal;\n#define SINGLE 1\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)

	private static let togetherKernel = MLXFast.metalKernel(
		name: "qwen4_accel_up_together",
		inputNames: ["rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
		outputNames: ["mixed", "injection"], source: togetherSource,
		header: "using namespace metal;\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)

	private static let togetherTwoSource: String? = Qwen4ExpWideWindows.edited(togetherSource, [
		("for (uint k = 0; k < count; k += 4u) {", "for (uint k = 0; k < count; k += 2u) {"), ("float acc[4]; ushort to[4];", "float acc[2]; ushort to[2];"),
		("for (uint i = 0; i < 4u; ++i) {", "for (uint i = 0; i < 2u; ++i) {"), ("qwen4_lane_sum<4>(acc, lane)", "qwen4_lane_sum<2>(acc, lane)"),
		("if (lane < 4u && k + lane < count)", "if (lane < 2u && k + lane < count)"),
	])
	private static let togetherTwoKernel: MLXFast.MLXFastKernel? = togetherTwoSource.map { source in
		MLXFast.metalKernel(
			name: "qwen4_accel_up_together_two",
			inputNames: ["rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
			outputNames: ["mixed", "injection"], source: source,
			header: "using namespace metal;\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)
	}

	/// At load check both halves, including the accumulator's fragment order and the slice used for the bound.
	private static func shortLayout(bytes: Bool = false) -> Bool {
		(try? withError { fault -> Bool in
			let probe = MLXFast.metalKernel(
				name: "qwen4_accel_up_near_layout" + (bytes ? "_b" : ""), inputNames: ["marker", "pad"], outputNames: ["checked"], source: Qwen4ExpAccelQ8.int8(bytes, #"""
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
constexpr auto next = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<next, execution_simdgroup> add;
auto ca2 = add.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb2 = add.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d2 = add.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(pad), dextents<int32_t, 2>(F, 16));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(pad), dextents<int32_t, 2>(F, 32));
constexpr auto small = matmul2d_descriptor(16, 32, F, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<small, execution_simdgroup> bop;
auto ps = P.template slice<F, 16>(0, 0); auto zs = Z.template slice<F, 32>(0, 0);
auto e = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
const uint lane = thread_position_in_grid.x;
checked[lane] = 0u;
if (ca.get_capacity() != 16 || cb.get_capacity() != 32 || d.get_capacity() != 16 || e.get_capacity() != 16) return;
const auto a = ca.get_multidimensional_index(uint16_t(0)), b = cb.get_multidimensional_index(uint16_t(0));
const auto v = d.get_multidimensional_index(uint16_t(0));
if (lane != thread_index_in_simdgroup || ca2.get_capacity() != 16 || cb2.get_capacity() != 32 || d2.get_capacity() != 16) return;
if ((uint(a[0]) | uint(b[0]) | uint(v[0])) & 3u) return;
if (uint(a[0]) > 12u || uint(b[0]) > 12u || uint(v[0]) > 12u ||
    uint(a[1]) > 7u || uint(b[1]) > 7u || uint(v[1]) > 7u) return;
for (uint16_t j = 0; j < 32; ++j) {
  const auto y = cb.get_multidimensional_index(j);
  const auto y2 = cb2.get_multidimensional_index(j);
  if (!cb2.is_valid_element(j) || y[0] != y2[0] || y[1] != y2[1]) return;
  if (!cb.is_valid_element(j) || y[0] != b[0] + (j & 3) + (j & 16) || y[1] != b[1] + 2 * (j & 12)) return;
  if (j >= 16) continue;
  const auto x = ca.get_multidimensional_index(j);
  const auto x2 = ca2.get_multidimensional_index(j);
  if (!ca2.is_valid_element(j) || x[0] != x2[0] || x[1] != x2[1]) return;
  if (!ca.is_valid_element(j) || x[0] != a[0] + (j & 3) + 2 * (j & 8) || x[1] != a[1] + 2 * (j & 4)) return;
  const auto o = d.get_multidimensional_index(j), r = e.get_multidimensional_index(j);
  const auto o2 = d2.get_multidimensional_index(j);
  if (!d2.is_valid_element(j) || o[0] != o2[0] || o[1] != o2[1]) return;
  if (!d.is_valid_element(j) || !e.is_valid_element(j) || o[0] != r[0] || o[1] != r[1] ||
      o[0] != v[0] + (j & 3) + 2 * (j & 8) || o[1] != v[1] + 2 * (j & 4)) return;
}
checked[lane] = marker[lane];
"""#), header: Qwen4ExpSettledQ8.matrixHeader, ensureRowContiguous: true)
			let markers = (1 ... 32).map { UInt32($0) }
			let made = probe([MLXArray(markers), MLXArray.zeros([512], dtype: .bfloat16)], template: [("F", 16)], grid: (32, 1, 1), threadGroup: (32, 1, 1),
				outputShapes: [[32]], outputDTypes: [.uint32])
			guard made.count == 1 else { return false }
			try checkedEval(made)
			try fault.check()
			return made[0].asArray(UInt32.self) == markers
		}) ?? false
	}

	private static let togetherShortKernel = shortKernel("", []), togetherWarmKernel = shortKernel("_warm", warmEdits)
	/// `Plan.brief` has one tile a threadgroup and stores nothing.
	private static let warmEdits: [(String, String)] = [
		("own_tile = simdgroup_index_in_threadgroup;\n", "own_tile = simdgroup_index_in_threadgroup;\nconst bool keep = threads_per_threadgroup.x != 32u;\n"),
		("if (lane < uint(MT * NT / 16) && m >= from) {", "if (keep && lane < uint(MT * NT / 16) && m >= from) {"),
		("if (t >= from) injection", "if (keep && t >= from) injection"),
	]
	private static func shortKernel(_ name: String, _ more: [(String, String)], ahead: String = "", _ codes: Int = 0) -> MLXFast.MLXFastKernel? {
		guard let near = togetherTwoSource.flatMap({ Qwen4ExpWideWindows.edited($0, shortEdits + more) }), let source = Qwen4ExpHCFront.inBytes(near, codes) else { return nil }
		return MLXFast.metalKernel(
			name: "qwen4_accel_up_together_two_near" + name + (codes > 0 ? "_b\(codes)" : ""),
			inputNames: ["rest", "grp", "lim", "codes", "pairs", "caps", "gate", "combined", "normed", "act"],
			outputNames: ["mixed", "injection"], source: ahead + source,
			header: "using namespace metal;\n" + Qwen4ExpLaneSums.header + own, ensureRowContiguous: true)
	}
	private static let readsEarly = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UP_EARLY")
	/// On the text behind `shortEdits`. There a turn of 64 columns reads both halves, runs both products and only then asks for scales, biases and the rows'
	/// group sums, which it needs at once; the next turn waits for its first half. Here they are asked for ahead of the products, and the next turn's first
	/// half between the two. The last turn reads its own once more, which lies inside the arrays as every turn does.
	private static let earlyEdits: [(String, String)] = [
		(#"""
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < K / 64; ++g) {
    Half h0, h1; READ(h0, xl + g * 64, cl + g * 64) READ(h1, xl + g * 64 + 32, cl + g * 64 + 32)
    TIMES(op1, h0) TIMES(op2, h1)
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / 4; ++c) {
      const device bfloat* k_ = kl + g * 64 + int(c >> 1) * 16;
      const float4 sv = float4(*(const device bfloat4*)k_), bv = float4(*(const device bfloat4*)(k_ + 32));
      const float2 gx = gl[g + int(c & 1) * 8 * (K / 64)];
"""#, #"""
  Half ahead_; READ(ahead_, xl, cl)
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < K / 64; ++g) {
    Half h0 = ahead_, h1; READ(h1, xl + g * 64 + 32, cl + g * 64 + 32)
    float4 scale_[2], shift_[2]; float2 sums_[2];
    _Pragma("clang loop unroll(full)")
    for (int h = 0; h < 2; ++h) {
      const device bfloat* k_ = kl + g * 64 + h * 16;
      scale_[h] = float4(*(const device bfloat4*)k_); shift_[h] = float4(*(const device bfloat4*)(k_ + 32)); sums_[h] = gl[g + h * 8 * (K / 64)];
    }
    TIMES(op1, h0)
    { const int then_ = min(g + 1, K / 64 - 1); READ(ahead_, xl + then_ * 64, cl + then_ * 64) }
    TIMES(op2, h1)
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / 4; ++c) {
      const float4 sv = scale_[c >> 1], bv = shift_[c >> 1];
      const float2 gx = sums_[c & 1];
"""#),
	]
	private static let shortEdits: [(String, String)] = [
		(#"""
uint count = 0u; bool every = false;
{
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(codes) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
  constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, metal::execution_simdgroup> op;
  auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
  auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
"""#, #"""
uint count = 0u; bool every = ALL != 0;
{
  constexpr auto first_ = matmul2d_descriptor(MT, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply), next_ = matmul2d_descriptor(MT, NT, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<first_, metal::execution_simdgroup> op1; matmul2d<next_, metal::execution_simdgroup> op2;
  auto ca = op1.template get_left_input_cooperative_tensor<bfloat, half, float>(); auto cb = op1.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto il = op1.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
constexpr int AV = 4, BV = 8;
struct Half { ushort4 a[AV]; uint b[BV]; };
#define READ(to, x_, c_) { \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < AV; ++c) to.a[c] = *(const device ushort4*)((x_) + (c & 1) * 8 * K + ((c >> 1) & 1) * 16); \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < BV; ++c) to.b[c] = *(const device uint*)((c_) + (c & 1) * 8 * K + (c >> 2) * 16 + ((c >> 1) & 1) * 16 * K); }
#define TIMES(op, of) { \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < AV; ++c) { const bfloat4 v_ = as_type<bfloat4>(of.a[c]); ca[uint16_t(4 * c)] = v_.x; ca[uint16_t(4 * c + 1)] = v_.y; ca[uint16_t(4 * c + 2)] = v_.z; ca[uint16_t(4 * c + 3)] = v_.w; } \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < BV; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
  op.run(ca, cb, il); }
const auto a0_ = ca.get_multidimensional_index(uint16_t(0)), b0_ = cb.get_multidimensional_index(uint16_t(0));
"""#),
		(#"""
  bool placed = simd_all(uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C);
  if (placed) _Pragma("clang loop unroll(full)")
"""#, #"""
  _Pragma("clang loop unroll(full)")
"""#),
		(#"""
    placed = placed && (ni[c] & 3u) == 0u && ni[c] < uint(NT) && mi[c] < uint(MT);
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 0; j < 4; ++j) {
      const uint16_t i = 4 * c + j;
      placed = placed && il.is_valid_element(i) && ib.is_valid_element(i);
      const auto a = il.get_multidimensional_index(i), d = ib.get_multidimensional_index(i);
      placed = placed && uint(a[0]) == uint(ni[c]) + j && uint(a[1]) == uint(mi[c])
        && uint(d[0]) == uint(a[0]) && uint(d[1]) == uint(a[1]);
    }
  }
  // Results in other places: nothing below reads or stores them, and every value goes through the reference's order.
  every = ALL != 0 || !simd_all(placed);
  if (PROBE != 0) { if (lane == 0u && from == 0u && n0 == 0u) injection[0] = bfloat(every ? 1.0f : 0.0f); return; }
  uint marks = 0u;
"""#, #"""
  }
  every = ALL != 0;
  if (PROBE != 0) { if (lane == 0u && from == 0u && n0 == 0u) injection[0] = bfloat(every ? 1.0f : 0.0f); return; }
  uint marks = 0u;
  const device bfloat* xl = rest + (m0 + uint(a0_[1])) * uint(K) + uint(a0_[0]);
  const device int8_t* cl = codes + (n0 + uint(b0_[1])) * uint(K) + uint(b0_[0]);
  const device bfloat* kl = pairs + (n0 >> 5u) * uint(K) + ni[0];
  const device float2* gl = (const device float2*)grp + (m0 + mi[0]) * uint(K / 64);
"""#),
		(#"""
    auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
    op.run(ls, ys, il);
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / 4; ++c) {
      const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
      const float4 sv = float4(*(const device bfloat4*)(pairs + at)), bv = float4(*(const device bfloat4*)(pairs + at + 32u));
      const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
"""#, #"""
    Half h0, h1; READ(h0, xl + g * 64, cl + g * 64) READ(h1, xl + g * 64 + 32, cl + g * 64 + 32)
    TIMES(op1, h0) TIMES(op2, h1)
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / 4; ++c) {
      const device bfloat* k_ = kl + g * 64 + int(c >> 1) * 16;
      const float4 sv = float4(*(const device bfloat4*)k_), bv = float4(*(const device bfloat4*)(k_ + 32));
      const float2 gx = gl[g + int(c & 1) * 8 * (K / 64)];
"""#),
		(#"""
    const bool4 same = (all(one) ? one : ga == up_gates(b, gate)) && isfinite(d) && isfinite(a) && isfinite(b) && abs(tot[c]) > 0x1p-60f;
"""#, #"""
    const bool4 same = (all(one) ? one : ga == up_gates(b, gate)) && abs(tot[c]) + d < 0x1.ffp127f && abs(tot[c]) > 0x1p-60f;
"""#),
	]

	private static let own = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
typedef \(oneSize ? "float" : "float4") Size;
#define LARGEST(v) \(oneSize ? "max(max(v.x, v.y), max(v.z, v.w))" : "v")
inline bfloat4 up_gates(bfloat4 x, const device bfloat* gate) { const ushort4 u = as_type<ushort4>(x); return bfloat4(gate[u.x], gate[u.y], gate[u.z], gate[u.w]); }
""" + Qwen4ExpAccelQ8.coverHeader

	/// The single form as in `b9fef709`: nothing is shared between the SIMD groups of a threadgroup. Sizes and second pass as in `mainSource`.
	private static let togetherSource = """
const uint lane = thread_index_in_simdgroup, own_tile = simdgroup_index_in_threadgroup;
// 104 rows are no whole number of tiles: the last one starts eight rows early and leaves the rows before `from` to its neighbour.
constexpr bool swap_axes = \(pairedTiles ? "true" : "false") && W == 128 && TOGETHER == 4;
constexpr bool beside = swap_axes || (\(pairedTiles ? "true" : "false") && W == 104 && TOGETHER == 8);
constexpr uint tall = beside ? uint(TOGETHER / 2) : uint(TOGETHER);
const uint bx = swap_axes ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint by = swap_axes ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y;
const uint from = (bx * tall + own_tile % tall) * uint(MT), m0 = min(from, uint(W - MT));
const uint n0 = (by * (beside ? 2u : 1u) + own_tile / tall) * uint(NT);
// At 104 rows only seven of the eight row tiles contribute. All barriers here are local to one SIMD group.
if (from >= uint(W)) return;
threadgroup bfloat gates_[MT * NT * TOGETHER];
threadgroup ushort open_[MT * NT * TOGETHER];
threadgroup bfloat* gates = gates_ + own_tile * uint(MT * NT);
threadgroup ushort* open = open_ + own_tile * uint(MT * NT);
uint count = 0u; bool every = false;
{
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(codes) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
  constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, metal::execution_simdgroup> op;
  auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
  auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
  // The allowance: 16 row factors times 16 column factors, all non-negative, bf16 and rounded up; the closing factor below carries 2^-6.
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * 16u, dextents<int32_t, 2>(16, MT));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(caps) + n0 * 16u, dextents<int32_t, 2>(16, NT));
  constexpr auto small = matmul2d_descriptor(MT, NT, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<small, metal::execution_simdgroup> bop;
  auto ps = P.template slice<16, MT>(0, 0); auto zs = Z.template slice<16, NT>(0, 0);
  auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
  // Where each result sits is the library's choice: MT * NT / 32 a thread, four neighbouring outputs of one row together, alike in the three products.
  constexpr uint C = uint(MT * NT / 32);
  float4 tot[C / 4]; Size run[C / 4]; ushort mi[C / 4], ni[C / 4];
  bool placed = simd_all(uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C);
  if (placed) _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / 4; ++c) {
    const auto at = il.get_multidimensional_index(uint16_t(4 * c));
    tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
    placed = placed && (ni[c] & 3u) == 0u && ni[c] < uint(NT) && mi[c] < uint(MT);
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 0; j < 4; ++j) {
      const uint16_t i = 4 * c + j;
      placed = placed && il.is_valid_element(i) && ib.is_valid_element(i);
      const auto a = il.get_multidimensional_index(i), d = ib.get_multidimensional_index(i);
      placed = placed && uint(a[0]) == uint(ni[c]) + j && uint(a[1]) == uint(mi[c])
        && uint(d[0]) == uint(a[0]) && uint(d[1]) == uint(a[1]);
    }
  }
  // Results in other places: nothing below reads or stores them, and every value goes through the reference's order.
  every = ALL != 0 || !simd_all(placed);
  if (PROBE != 0) { if (lane == 0u && from == 0u && n0 == 0u) injection[0] = bfloat(every ? 1.0f : 0.0f); return; }
  uint marks = 0u;
  if (!every) {
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < K / 64; ++g) {
    auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
    op.run(ls, ys, il);
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / 4; ++c) {
      const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
      const float4 sv = float4(*(const device bfloat4*)(pairs + at)), bv = float4(*(const device bfloat4*)(pairs + at + 32u));
      const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
      // sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
      const float4 bp = fma(sv, 128.0f, bv);
      const float4 dg = float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]);
      const float4 t = fma(dg, sv, gx.x * bp);
      tot[c] += t;
#ifndef HC_UP_COVER
      // With HC_UP_COVER, ib includes these charges per output. Using the exact group
      // terms in the norm bound changes their charge by at most nine roundoffs times
      // the error in the terms, within the 2^-6 margin on the complete allowance.
      float4 size = fma(abs(t), 5.0f, abs(tot[c]));
      size += gx.y * abs(sv);   // what the product itself can lose, from the rows pass
      run[c] += LARGEST(size);
#endif
    }
  }
  bop.run(ps, zs, ib);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / 4; ++c) {
    const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
    // Only the gate of the bf16 value goes on. It never falls as its argument rises (checked for every bf16 number at load), so where
    // both ends of the allowance have the same gate, the reference's value has that gate too.
    const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d), ga = up_gates(a, gate);
    const bool4 one = a == b;
    const bool4 same = (all(one) ? one : ga == up_gates(b, gate)) && isfinite(d) && isfinite(a) && isfinite(b) && abs(tot[c]) > 0x1p-60f;
    *(threadgroup bfloat4*)(gates + uint(mi[c]) * uint(NT) + ni[c]) = ga;
    marks |= m0 + mi[c] < from ? 0u : ((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u)) << (4u * c);
  }
  }
  const uint own = popcount(marks); uint to = simd_prefix_exclusive_sum(own);
  count = every ? uint(MT * NT) : simd_sum(own);
  while (marks != 0u) { const uint i = ctz(marks); marks &= marks - 1u; open[to++] = ushort(uint(mi[i >> 2u]) * uint(NT) + ni[i >> 2u] + (i & 3u)); }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
// The open values again, four at a time, as the reference adds them: octets, scale and bias, then 32 lanes in pairs.
_Pragma("clang loop unroll(disable)")
for (uint k = 0; k < count; k += 4u) {
  float acc[4]; ushort to[4];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 4u; ++i) {
    const uint at = min(k + i, count - 1u);
    to[i] = every ? ushort(at) : open[at];
    const uint m = m0 + to[i] / uint(NT), n = n0 + to[i] % uint(NT);
    const uint4 xw = *(const device uint4*)(act + m * uint(K) + lane * 8u);
    const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
    const uint2 ww = *(const device uint2*)(codes + n * uint(K) + lane * 8u) ^ 0x80808080u;
    // Fused, as in `mainSource`.
    const float4 ca = float4(as_type<uchar4>(ww.x)), cb = float4(as_type<uchar4>(ww.y));
    float q = xa.x * ca.x; q = fma(xa.y, ca.y, q); q = fma(xa.z, ca.z, q); q = fma(xa.w, ca.w, q);
    q = fma(xc.x, cb.x, q); q = fma(xc.y, cb.y, q); q = fma(xc.z, cb.z, q); q = fma(xc.w, cb.w, q);
    float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
    const uint c0 = ((n >> 5u) * uint(K / 64) + (lane >> 3u)) * 64u + (n & 31u);
    acc[i] = 0.0f + fma(float(pairs[c0]), q, s * float(pairs[c0 + 32u]));
  }
  const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
  if (lane < 4u && k + lane < count) gates[to[lane]] = gate[as_type<ushort>(value)];
}
simdgroup_barrier(mem_flags::mem_threadgroup);
// The mix: output 32 (c / 8) + 8 s + c % 8 of the bank is column c of stream s. The gates times the normed streams, the explicit zero and the
// three additions as the reference has them. Four columns of one row a lane.
static_assert(MT * NT / 16 <= 32, "a lane for every piece");
const uint r = lane % uint(MT), m = m0 + r, part = lane / uint(MT);
if (lane < uint(MT * NT / 16) && m >= from) {
  const uint col = (n0 >> 2u) + part * 4u, base = r * uint(NT) + (part >> 1u) * 32u + (part & 1u) * 4u;
  bfloat4 g[4];
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < 4u; ++s)
    g[s] = *(const threadgroup bfloat4*)(gates + base + s * 8u) * *(const device bfloat4*)(normed + m * 8192u + s * 2048u + col) + bfloat(0);
  *(device bfloat4*)(mixed + m * 2048u + col) = (g[3] + (g[2] + (g[1] + g[0]))) * bfloat(0.25f);
}
if (n0 == 0u) for (uint a = lane; a < uint(MT * 4); a += 32u) {
  const uint t = m0 + a / 4u;
  if (t >= from) injection[t * 4u + a % 4u] = bfloat(2.0f) * gate[as_type<ushort>(combined[t * 260u + 256u + a % 4u] / bfloat(4.0f))];
}
"""

	private static let mainSource = """
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup, me = sid * 32u + lane;
// 104 rows are no whole number of tiles: the last one starts eight rows early and leaves the rows before `from` to its neighbour.
const uint from = threadgroup_position_in_grid.x * uint(MT), m0 = min(from, uint(W - MT)), n0 = threadgroup_position_in_grid.y * uint(NT);
threadgroup bfloat gates[MT * NT];
threadgroup ushort open[MT * NT];
threadgroup uint counts[SG];
uint count = 0u, marks = 0u, to = 0u; bool every = false;
ushort where[MT * NT / (128 * SG)];
{
  #if !SINGLE
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device int8_t*>(top) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
  #endif
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + m0 * uint(K), dextents<int32_t, 2>(K, MT));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Y(const_cast<device int8_t*>(codes) + n0 * uint(K), dextents<int32_t, 2>(K, NT));
  constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SG>> op;
  auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
  auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
  #if SINGLE
  #define ih il
  #else
  auto h0 = H.template slice<64, MT>(0, 0);
  auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
  #endif
  // The allowance: 16 row factors times 16 column factors, all non-negative, bf16 and rounded up; the closing factor below carries 2^-6.
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + m0 * 16u, dextents<int32_t, 2>(16, MT));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(caps) + n0 * 16u, dextents<int32_t, 2>(16, NT));
  constexpr auto small = matmul2d_descriptor(MT, NT, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<small, execution_simdgroups<SG>> bop;
  auto ps = P.template slice<16, MT>(0, 0); auto zs = Z.template slice<16, NT>(0, 0);
  auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
  // Where each result sits is the library's choice: MT * NT / 32 a thread, four neighbouring outputs of one row together, alike in the three products.
  constexpr uint C = uint(MT * NT / (32 * SG)); static_assert(C <= 32u, "one bit an output");
  float4 tot[C / 4]; Size run[C / 4]; ushort mi[C / 4], ni[C / 4];
  bool placed = simd_all(uint(ih.get_capacity()) == C && uint(il.get_capacity()) == C && uint(ib.get_capacity()) == C);
  if (placed) _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / 4; ++c) {
    const auto at = ih.get_multidimensional_index(uint16_t(4 * c));
    tot[c] = 0.0f; run[c] = 0.0f; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
    placed = placed && (ni[c] & 3u) == 0u && ni[c] < uint(NT) && mi[c] < uint(MT);
    _Pragma("clang loop unroll(full)")
    for (uint16_t j = 0; j < 4; ++j) {
      const uint16_t i = 4 * c + j;
      placed = placed && ih.is_valid_element(i) && il.is_valid_element(i) && ib.is_valid_element(i);
      const auto a = ih.get_multidimensional_index(i), b = il.get_multidimensional_index(i), d = ib.get_multidimensional_index(i);
      placed = placed && uint(a[0]) == uint(ni[c]) + j && uint(a[1]) == uint(mi[c]) && uint(b[0]) == uint(a[0]) && uint(b[1]) == uint(a[1])
        && uint(d[0]) == uint(a[0]) && uint(d[1]) == uint(a[1]);
    }
  }
  // Results in other places: nothing below reads or stores them, and every value goes through the reference's order.
  every = ALL != 0 || !simd_all(placed);
  if (PROBE != 0) { if (me == 0u && from == 0u && n0 == 0u) injection[0] = bfloat(every ? 1.0f : 0.0f); return; }
  if (!every) {
  _Pragma("clang loop unroll(disable)")
  for (int g = 0; g < K / 64; ++g) {
    auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
    #if !SINGLE
    auto hs = H.template slice<64, MT>(g * 64, 0);
    op.run(hs, ys, ih);
    #endif
    op.run(ls, ys, il);
    _Pragma("clang loop unroll(full)")
    for (uint16_t c = 0; c < C / 4; ++c) {
      const uint n = n0 + ni[c], at = ((n >> 5u) * uint(K / 64) + uint(g)) * 64u + (n & 31u);
      const float4 sv = float4(*(const device bfloat4*)(pairs + at)), bv = float4(*(const device bfloat4*)(pairs + at + 32u));
      const float2 gx = ((const device float2*)grp)[(m0 + mi[c]) * uint(K / 64) + uint(g)];
      // sum x (s q + b) = s sum x (q - 128) + (b + 128 s) sum x
      const float4 bp = fma(sv, 128.0f, bv);
      #if SINGLE
      const float4 dg = float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]);
      #else
      const float4 dg = fma(float4(int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3])), gx.y, float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]));
      #endif
      const float4 t = fma(dg, sv, gx.x * bp);
      tot[c] += t;
      float4 size = fma(abs(t), 5.0f, abs(tot[c]));
      #if SINGLE
      size += gx.y * abs(sv);   // what the product itself can lose, from the rows pass
      #endif
      run[c] += LARGEST(size);
    }
  }
  bop.run(ps, zs, ib);
  _Pragma("clang loop unroll(full)")
  for (uint16_t c = 0; c < C / 4; ++c) {
    const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
    // Only the gate of the bf16 value goes on. It never falls as its argument rises (checked for every bf16 number at load), so where
    // both ends of the allowance have the same gate, the reference's value has that gate too.
    const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d), ga = up_gates(a, gate);
    const bool4 one = a == b;
    const bool4 same = (all(one) ? one : ga == up_gates(b, gate)) && isfinite(d) && isfinite(a) && isfinite(b) && abs(tot[c]) > 0x1p-60f;
    *(threadgroup bfloat4*)(gates + uint(mi[c]) * uint(NT) + ni[c]) = ga;
    marks |= m0 + mi[c] < from ? 0u : ((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u)) << (4u * c);
  }
  }
  _Pragma("clang loop unroll(full)")
  for (uint c = 0; c < C / 4; ++c) where[c] = ushort(uint(mi[c]) * uint(NT) + ni[c]);
  const uint own = popcount(marks); to = simd_prefix_exclusive_sum(own); count = simd_sum(own);
  if (lane == 0u) counts[sid] = every ? 0xffffffffu : count;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
{
  uint total = 0u; bool any = false;
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < uint(SG); ++s) { any = any || counts[s] == 0xffffffffu; to += s < sid ? counts[s] : 0u; total += counts[s]; }
  every = any; count = any ? uint(MT * NT) : total;
  if (!any) while (marks != 0u) { const uint i = ctz(marks); marks &= marks - 1u; open[to++] = ushort(where[i >> 2u] + (i & 3u)); }
}
if (count != 0u) {
threadgroup_barrier(mem_flags::mem_threadgroup);
// The open values again, four at a time, as the reference adds them: octets, scale and bias, then 32 lanes in pairs.
_Pragma("clang loop unroll(disable)")
for (uint k = sid * 4u; k < count; k += 4u * uint(SG)) {
  float acc[4]; ushort to[4];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 4u; ++i) {
    const uint at = min(k + i, count - 1u);
    to[i] = every ? ushort(at) : open[at];
    const uint m = m0 + to[i] / uint(NT), n = n0 + to[i] % uint(NT);
    const uint4 xw = *(const device uint4*)(act + m * uint(K) + lane * 8u);
    const float4 xa = float4(as_type<bfloat4>(xw.xy)), xc = float4(as_type<bfloat4>(xw.zw));
    const uint2 ww = *(const device uint2*)(codes + n * uint(K) + lane * 8u) ^ 0x80808080u;
    // Fused, as MLX's own sum is: from |x| of about 2^120 on x c alone can overflow, and a product rounded by itself gave NaN for its infinity.
    const float4 ca = float4(as_type<uchar4>(ww.x)), cb = float4(as_type<uchar4>(ww.y));
    float q = xa.x * ca.x; q = fma(xa.y, ca.y, q); q = fma(xa.z, ca.z, q); q = fma(xa.w, ca.w, q);
    q = fma(xc.x, cb.x, q); q = fma(xc.y, cb.y, q); q = fma(xc.z, cb.z, q); q = fma(xc.w, cb.w, q);
    float s = 0; s += xa.x; s += xa.y; s += xa.z; s += xa.w; s += xc.x; s += xc.y; s += xc.z; s += xc.w;
    const uint c0 = ((n >> 5u) * uint(K / 64) + (lane >> 3u)) * 64u + (n & 31u);
    acc[i] = 0.0f + fma(float(pairs[c0]), q, s * float(pairs[c0 + 32u]));
  }
  const bfloat value = bfloat(qwen4_lane_sum<4>(acc, lane));
  if (lane < 4u && k + lane < count) gates[to[lane]] = gate[as_type<ushort>(value)];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
}
// The mix: output 32 (c / 8) + 8 s + c % 8 of the bank is column c of stream s. The gates times the normed streams, the explicit zero and the
// three additions as the reference has them. Four columns of one row a lane.
for (uint piece = me; piece < uint(MT * NT / 16); piece += 32u * uint(SG)) {
  const uint r = piece % uint(MT), m = m0 + r, part = piece / uint(MT);
  if (m < from) continue;
  const uint col = (n0 >> 2u) + part * 4u, base = r * uint(NT) + (part >> 1u) * 32u + (part & 1u) * 4u;
  bfloat4 g[4];
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < 4u; ++s)
    g[s] = *(const threadgroup bfloat4*)(gates + base + s * 8u) * *(const device bfloat4*)(normed + m * 8192u + s * 2048u + col) + bfloat(0);
  *(device bfloat4*)(mixed + m * 2048u + col) = (g[3] + (g[2] + (g[1] + g[0]))) * bfloat(0.25f);
}
if (n0 == 0u) for (uint a = me; a < uint(MT * 4); a += 32u * uint(SG)) {
  const uint t = m0 + a / 4u;
  if (t >= from) injection[t * 4u + a % 4u] = bfloat(2.0f) * gate[as_type<ushort>(combined[t * 260u + 256u + a % 4u] / bfloat(4.0f))];
}
"""
}
