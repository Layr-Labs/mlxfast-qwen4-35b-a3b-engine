// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Whole prompts and whole verify rounds with made-up tokens, once, when the model has loaded. They choose between forms that give the same bits: how far
/// the host stays ahead, where a command buffer ends, how much threadgroup memory a launch holds. A launch timed by itself says little about those,
/// because they act through the memory and the launches around it. No prompt of a user or of a benchmark is seen here, and nothing of it is kept but the
/// choice: every session has caches and states of its own and gives them back.
///
/// A choice moves only after two sets of pairs, one behind the other, were faster by more than their own spread. The first set grows in steps, as long as
/// a gain worth having is still possible. Numbers in order are searched from the present one outwards, on each side until one is no faster. At the end the
/// whole prompt and every round are compared using two checksums of the output bits. A mismatch or a failed launch restores the initial choices.
/// `DARKBLOOM_QWEN4_REHEARSAL=0`: no rehearsal, the first choices stay. `force`: on any machine and depth (tests).
enum Qwen4ExpRehearsal {
	private static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REHEARSAL"] ?? "1")
		.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	static let forced = mode == "force"
	static let enabled = !["0", "false", "off", "no"].contains(mode)
	/// Seconds after which no further choice is tried. `DARKBLOOM_QWEN4_REHEARSAL_SECONDS`.
	private static let budget = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REHEARSAL_SECONDS"].flatMap { Double($0) } ?? 300
	/// Tokens of a rehearsed prompt.
	private static let promptTokens = 512

	/// What a choice is timed on.
	enum Leg: Hashable {
		case prompt
		/// Rounds of these widths, one behind the other.
		case rounds([Int])

		var label: String {
			switch self {
			case .prompt: return "prompt"
			case .rounds(let widths): return "round " + widths.map(String.init).joined(separator: "+")
			}
		}
		/// The legs with most of the time at stake go first, should the seconds run out.
		var place: Int {
			switch self {
			case .prompt: return 2
			case .rounds(let widths): return widths.contains(128) ? 0 : widths.contains(104) ? 1 : 3
			}
		}
		/// Pairs after which the first set is looked at, pairs of the second one, and the least gain that counts, in milliseconds: a millisecond of a
		/// prompt is worth less than one of a round, and takes longer to see.
		var pairs: (looks: [Int], again: Int, least: Double) { self == .prompt ? ([8, 20, 40], 24, 0.05) : ([8, 20, 40, 64], 32, 0.02) }
	}

	/// Forms with the same bits; `now` serves. `set` puts another one in its place, between two rounds.
	private struct Choice {
		let name: String
		let leg: Leg
		let options: [String]
		var now: Int
		/// Before all others, whatever its leg.
		var first = false
		/// The options are numbers in order.
		var ordered = false
		let set: (Int) -> Void
		var place: Int { first ? -1 : leg.place }
	}
	/// The present option of every choice, with a number for each set of them: `Qwen4ExpWideBlock.variant`.
	private final class Sets {
		private var present: [Int], known: [[Int]: Int]
		init(_ first: [Int]) { (present, known) = (first, [first: 0]) }
		func change(_ choice: Int, _ option: Int) {
			present[choice] = option
			let number = known[present] ?? known.count
			known[present] = number
			Qwen4ExpWideBlock.variant = number
		}
	}
	private static let lock = NSLock()
	nonisolated(unsafe) private static var choices = [Choice]()

	/// `options[now]` serves already. Every option has to have passed its own comparison. `first`: tried before all others.
	/// `ordered`: numbers from small to large.
	static func offer(
		_ name: String, on leg: Leg, _ options: [String], now: Int = 0, first: Bool = false, ordered: Bool = false, set: @escaping (Int) -> Void
	) {
		guard enabled, options.count > 1, options.indices.contains(now) else { return }
		// A later offer of the same name takes the place of the first: its launches were chosen after it.
		lock.withLock {
			choices.removeAll { $0.name == name && $0.leg == leg }
			choices.append(Choice(name: name, leg: leg, options: options, now: now, first: first, ordered: ordered, set: set))
		}
	}

	static func reset() { lock.withLock { choices.removeAll() } }

	private static func say(_ text: String) {
		FileHandle.standardError.write(Data("[qwen4-rehearsal] \(text)\n".utf8))
	}

	// MARK: One session

	private struct Refused: Error {}

	/// A request of its own: paged caches, recurrent states and a position, as the stepper and the engine make them.
	private final class Session {
		private let net: Qwen4ExpTextModel
		private let adapter: CBv2SteppableLanguageModelAdapter
		private let backend: PagedKVBackend
		private let caches: [PagedLayerCache]
		private let rows: [CBv2SequenceKV?]
		private let state: CBv2RecurrentRequestState
		private(set) var position = 0
		static let length = 4096

		init(_ net: Qwen4ExpTextModel) throws {
			self.net = net
			adapter = CBv2SteppableLanguageModelAdapter(net)
			let kinds = net.cbv2LayerKinds
			guard let attention = net.model.layers.first(where: { $0.selfAttn != nil })?.selfAttn else { throw Refused() }
			let type = Qwen4ExpNativeSparseGQA.activationType(attention.qNorm.weight.dtype)
			backend = try PagedKVBackend.segmented(
				admittedGrantBytes: 1 << 30, layerKinds: kinds, layerDTypes: kinds.map { _ in type }, maxPrefillChunk: Qwen4ExpRehearsal.promptTokens,
				nominalMaxSequenceLength: Self.length, maxBufferLength: GPU.deviceInfo().maxBufferSize)
			caches = backend.makeLayerCaches()
			rows = try backend.makeSequenceState(layerKinds: kinds, promptLength: 0, maxLength: Self.length)
			state = try CBv2RecurrentRequestState(spec: net.cbv2RecurrentStateSpec)
		}

		func close() {
			Stream.gpu.synchronize()
			if !state.isReleased { try? state.release() }
			for cache in caches { cache.setRows([]) }
			backend.release(rows)
		}

		private func bindRows() {
			for (cache, row) in zip(caches, rows) { cache.setRows(row.map { [$0] } ?? []) }
		}

		/// Milliseconds until the host has the first token. `kept`: the last row's scores.
		func prompt(_ kept: ((MLXArray) -> Void)? = nil) throws -> Double {
			let tokens = Qwen4ExpRehearsal.tokens(0 ..< Qwen4ExpRehearsal.promptTokens)
			bindRows()
			let start = DispatchTime.now().uptimeNanoseconds
			let turn = try state.bind()
			let all = adapter.forward(tokens: tokens, caches: caches, recurrentState: [turn])
			let roots = try turn.evaluate(), last = all[0..., -1, 0...], first = argMax(last, axis: -1)
			asyncEval([first] + roots + caches.flatMap { $0.innerState() })
			_ = first.item(Int.self)
			let time = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1e6
			kept?(last)
			try turn.commit()
			position += Qwen4ExpRehearsal.promptTokens
			return time
		}

		/// Milliseconds until the host has a round's tokens. Every row is kept. `kept`: scores, residual and states.
		func round(_ width: Int, _ kept: (([MLXArray]) -> Void)? = nil) throws -> Double {
			let tokens = Qwen4ExpRehearsal.tokens(position - Qwen4ExpRehearsal.promptTokens ..< position - Qwen4ExpRehearsal.promptTokens + width)
			bindRows()
			let start = DispatchTime.now().uptimeNanoseconds
			let turn = try state.bind(), fill = CBv2DeferredHostFill.open()
			// An evaluation can throw before the normal fill boundary. Drain and detach the scope on that path too.
			defer { fill.close(); fill.run() }
			for row in rows { row?.beginSpeculativeWrite() }
			for cache in caches { cache.mtpSerializesRectangularAttention = true }
			func build() throws -> (picks: MLXArray, all: [MLXArray]) {
				let out = net.cbv2ForwardWithHiddenCaptured(tokens, caches: caches, recurrentState: [turn], positionIds: nil)
				let roots = try turn.evaluate(), picks = argMax(out.logits, axis: -1)
				fill.close()
				fill.run()
				asyncEval([picks, out.lastHidden] + roots + caches.flatMap { $0.innerState() })
				return (picks, [out.logits, out.lastHidden] + roots)
			}
			let limits = net.wideSpeculativeCommandBufferLimits
			let out = try limits.map { try GPU.withCommandBufferLimits($0, build) } ?? build()
			eval(out.picks)
			let time = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1e6
			kept?(out.all)
			try turn.commit(keepPositions: width)
			for (cache, row) in zip(caches, rows) {
				guard let row else { continue }
				CBv2Qwen4IndexerBind.harvest(cache, into: row)
				row.commitSpeculativeWrite()
			}
			position += width
			return time
		}
	}

	/// Ordinary ids, the ones of the worker's own warm-up; they repeat after the prompt, as copied text does.
	private static func tokens(_ places: Range<Int>) -> MLXArray {
		MLXArray(places.map { Int32(100 + ($0 % promptTokens) * 7919 % limit) }, [1, places.count])
	}
	nonisolated(unsafe) private static var limit = 20_000

	// MARK: Timing

	/// Times of a leg, one after another. Rounds share a session until its caches are full.
	private final class Clock {
		let net: Qwen4ExpTextModel
		private var session: Session?
		init(_ net: Qwen4ExpTextModel) { self.net = net }

		func close() {
			session?.close()
			session = nil
		}

		func time(_ leg: Leg) throws -> Double {
			try withError { fault in
				let time: Double
				switch leg {
				case .prompt:
					close()
					Memory.clearCache()
					let fresh = try Session(net)
					session = fresh
					time = try fresh.prompt()
					close()
				case .rounds(let widths):
					if session.map({ $0.position == 0 || $0.position + widths.reduce(0, +) > Session.length }) ?? true {
						close()
						let fresh = try Session(net)
						session = fresh
						_ = try fresh.prompt()
						// The first round behind a prompt meets other memory than those after it.
						for w in widths { _ = try fresh.round(w) }
					}
					guard let session else { throw Refused() }
					time = try widths.reduce(0) { try $0 + session.round($1) }
				}
				try fault.check()
				return time
			}
		}
	}

	/// `count` more pairs of `a` and `b`: how much faster `b` was in each, in milliseconds.
	private static func more(_ clock: Clock, _ choice: Choice, _ a: Int, _ b: Int, _ count: Int, _ differences: inout [Double]) throws {
		for p in 0 ..< count {
			var times = [0.0, 0.0]
			for side in p % 2 == 0 ? [0, 1] : [1, 0] {
				choice.set(side == 0 ? a : b)
				times[side] = try clock.time(choice.leg)
			}
			differences.append(times[0] - times[1])
		}
	}

	/// The middle three fifths of the differences, and their spread.
	private static func gain(_ all: [Double]) -> (mean: Double, spread: Double) {
		let differences = all.sorted(), pairs = differences.count, cut = pairs / 5, middle = differences[cut ..< pairs - cut]
		let mean = middle.reduce(0, +) / Double(middle.count)
		// The spread of a trimmed mean comes from the values with the outer ones moved to the border.
		let moved = differences.map { min(max($0, middle.first!), middle.last!) }, center = moved.reduce(0, +) / Double(pairs)
		let variance = moved.reduce(0) { $0 + ($1 - center) * ($1 - center) } / Double(pairs - 1)
		return (mean, variance.squareRoot() * Double(pairs).squareRoot() / Double(middle.count))
	}

	/// Whether `b` is faster than `a` in both sets of pairs, whether it was at least not slower in the first, and what to say of it.
	private static func faster(_ clock: Clock, _ choice: Choice, _ a: Int, _ b: Int) throws -> (wins: Bool, near: Bool, note: String) {
		let (looks, again, least) = choice.leg.pairs
		for option in [a, b] {
			choice.set(option)
			_ = try clock.time(choice.leg)
		}
		var first = [Double](), seen = (mean: 0.0, spread: 0.0), held = false
		for (i, count) in looks.enumerated() {
			try more(clock, choice, a, b, count - first.count, &first)
			seen = gain(first)
			// Looked at before its end, the set has to show more.
			held = seen.mean > max(least, (i == looks.count - 1 ? 2.5 : 3.5) * seen.spread)
			if held || seen.mean + seen.spread <= least { break }
		}
		var note = String(format: "%@ %+.3f+-%.3f of %d", choice.options[b], -seen.mean, seen.spread, first.count)
		guard held else { return (false, seen.mean > 0, note) }
		var second = [Double]()
		try more(clock, choice, a, b, again, &second)
		let other = gain(second)
		note += String(format: ", %+.3f+-%.3f", -other.mean, other.spread)
		return (other.mean > max(least, 1.5 * other.spread), true, note)
	}

	// MARK: The rehearsal

	/// Where work is handed over: no launch changes, only what the host has sent ahead and where a command buffer ends.
	private static var handover: [Choice] {
		typealias Plan = Qwen4ExpLayerSubmission.Plan
		func label(_ value: Any) -> String {
			let mirror = Mirror(reflecting: value)
			return mirror.displayStyle == .optional ? mirror.children.first.map { "\($0.value)" } ?? "none" : "\(value)"
		}
		func choice<Value: Equatable>(_ name: String, _ leg: Leg, _ now: Value, _ others: [Value], _ set: @escaping (Value) -> Void) -> Choice {
			let all = [now] + others.filter { $0 != now }
			return Choice(name: name, leg: leg, options: all.map { label($0) }, now: 0) { set(all[$0]) }
		}
		func number(_ name: String, _ leg: Leg, _ now: Int, _ values: [Int], _ set: @escaping (Int) -> Void) -> Choice {
			let all = Set(values + [now]).sorted()
			return Choice(name: name, leg: leg, options: all.map { "\($0)" }, now: all.firstIndex(of: now)!, ordered: true) { set(all[$0]) }
		}
		typealias Adapter = CBv2SteppableLanguageModelAdapter
		// How far ahead and where a buffer ends belong together. By others' times the second goes up and down from one number to the next: no search.
		struct Hand: Equatable, CustomStringConvertible {
			var ahead: Int, operations: Int
			var description: String { "\(ahead) ahead, \(operations) operations" }
		}
		let hand = Hand(ahead: Adapter.standalonePromptPace, operations: Adapter.standalonePromptOperations ?? 50)
		var prompt = choice("submissions ahead of the GPU, operations a command buffer", .prompt, hand,
			[Hand(ahead: 2, operations: 26), Hand(ahead: 2, operations: 25), Hand(ahead: 2, operations: 24), Hand(ahead: 1, operations: 26),
				Hand(ahead: 0, operations: 24), Hand(ahead: 0, operations: 28)]) {
			(Adapter.standalonePromptPace, Adapter.standalonePromptOperations) = ($0.ahead, $0.operations)
		}
		prompt.first = true
		var made = [
			prompt,
			choice("operations of the first two submissions", .prompt, Adapter.standalonePromptFirstOperations ?? 50, [8]) {
				Adapter.standalonePromptFirstOperations = $0
			},
		]
		// Only what no whole-request time has settled: the recurrence's and the mixers' code a launch ahead, new arrays at 128 rows,
		// eight of a short buffer against four and the orders of the injection and of the shared down have theirs, and stay out.
		for w in [128, 104, 24] {
			// The opening round is over soon; what the host leaves behind it reaches the next one.
			let leg = Leg.rounds(w == 24 ? [24, 104] : [w])
			made.append(number("\(w) rows, layers ahead of the GPU", leg, Plan.widePace[w] ?? 0, [1, 2, 3]) { Plan.widePace[w] = $0 })
			made.append(number("\(w) rows, last layers without a wait", leg, Plan.freeLayers[w] ?? 1, w == 24 ? [2, 3, 4, 6] : [0, 1, 2, 3]) { Plan.freeLayers[w] = $0 })
			made.append(number("\(w) rows, first layers in short buffers", leg, Plan.shortLayers[w] ?? 0, [1, 2, 3, 4]) { Plan.shortLayers[w] = $0 })
			made.append(number("\(w) rows, operations of a short buffer", leg, Plan.openingOperations[w] ?? 4, [6, 8, 12, 16]) { Plan.openingOperations[w] = $0 })
		}
		typealias Order = Qwen4ExpLaunchOrder
		made += [
			choice("order: the attention's keys ahead of its query", .rounds([104, 128]), Order.keys, [0, 1]) { Order.keys = $0 },
			choice("order: the shared expert beside the router's choice or the route", .rounds([104, 128]), Order.router, [4, 5]) { Order.router = $0 },
		]
		let present = Qwen4ExpDecodeCommandBuffers.wideMTP?.operations ?? 0
		if present > 0 {
			made.append(choice("operations a command buffer", .rounds([104, 128]), present, [24]) {
				Qwen4ExpDecodeCommandBuffers.wideMTP = .init(operations: $0, megabytes: 1 << 20)
			})
		}
		return made
	}

	static func run(_ net: Qwen4ExpTextModel) {
		guard enabled, forced || (net.model.layers.count == 40 && Qwen4ExpHCPrefillNax.available), Device.defaultDevice().deviceType == .gpu
		else { return }
		let listed = lock.withLock { choices } + handover
		let given = listed.enumerated().sorted { ($0.element.place, $0.offset) < ($1.element.place, $1.offset) }.map(\.element)
		let sets = Sets(given.map(\.now))
		let offered = given.enumerated().map { i, choice in
			Choice(name: choice.name, leg: choice.leg, options: choice.options, now: choice.now, first: choice.first, ordered: choice.ordered) { option in
				choice.set(option)
				sets.change(i, option)
			}
		}
		limit = min(20_000, net.vocabularySize - 101)
		let start = DispatchTime.now().uptimeNanoseconds
		func seconds() -> Double { Double(DispatchTime.now().uptimeNanoseconds &- start) / 1e9 }
		var now = offered
		let clock = Clock(net)
		defer {
			clock.close()
			reset()
			for layer in net.model.layers { layer.wideExperts.settleVariant() }
			Memory.clearCache()
		}
		func put(_ all: [Choice]) { for choice in all { choice.set(choice.now) } }
		do {
			for (i, choice) in offered.enumerated() {
				var best = choice.now, notes = [String]()
				let others = choice.options.indices.filter { $0 != choice.now }
				let sides = choice.ordered ? [others.filter { $0 > choice.now }, others.filter { $0 < choice.now }.reversed()] : others.map { [$0] }
				for side in sides where !choice.ordered || best == choice.now {
					for option in side {
						guard seconds() < budget else { break }
						let seen = try faster(clock, choice, best, option)
						notes.append(seen.note)
						if seen.wins { best = option }
						if !seen.near { break }
					}
				}
				choice.set(best)
				now[i].now = best
				say("\(choice.leg.label), \(choice.name): \(choice.options[best]) serves" + (best == choice.now ? "" : ", not \(choice.options[choice.now])")
					+ " (ms: " + notes.joined(separator: "; ") + ")")
			}
			clock.close()
			if let wrong = try differs(net, { put(offered) }, { put(now) }) {
				put(offered)
				say("\(wrong) differs: all choices go back")
			}
		} catch {
			put(offered)
			say("a launch failed: all choices go back")
		}
		say(String(format: "%d choices, %.0f s", offered.count, seconds()))
	}

	/// The first of a prompt and rounds of 24, 104 and 128 rows whose scores, residual or states are not the same after both.
	private static func differs(_ net: Qwen4ExpTextModel, _ before: @escaping () -> Void, _ after: @escaping () -> Void) throws -> String? {
		try withError { fault in
			var all = [[(name: String, sums: MLXArray)]]()
			for put in [before, after] {
				put()
				let session = try Session(net)
				defer { session.close() }
				var seen = [(name: String, sums: MLXArray)]()
				_ = try session.prompt { seen.append(("the prompt", digest([$0]))) }
				for w in [24, 104, 128, 104] { _ = try session.round(w) { seen.append(("a round of \(w)", digest($0))) } }
				eval(seen.map(\.sums))
				try fault.check()
				all.append(seen)
			}
			for (a, b) in zip(all[0], all[1]) where !(a.sums .== b.sums).all().item(Bool.self) { return a.name }
			return nil
		}
	}

	/// Two sums over the bits of every array, one of them by place.
	private static func digest(_ arrays: [MLXArray]) -> MLXArray {
		let sums = arrays.flatMap { array -> [MLXArray] in
			let bits = contiguous(array).view(dtype: array.dtype.size == 2 ? .uint16 : .uint32).flattened().asType(.uint32)
			let place = MLXArray(0 ..< Int32(bits.size)).asType(.uint32)
			let one: MLXArray = (bits * (place * UInt32(2_654_435_761) + UInt32(1))).sum()
			let two: MLXArray = ((bits ^ (place * UInt32(40_503))) * UInt32(2_246_822_519)).sum()
			return [one, two]
		}
		let all = stacked(sums)
		eval(all)
		return all
	}
}
