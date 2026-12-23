// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// Whole prompts and whole verify rounds with made-up tokens, once, when the model has loaded. They choose between forms that give the same bits: how far
/// the host stays ahead, where a command buffer ends, how much threadgroup memory a launch holds. A launch timed by itself says little about those,
/// because they act through the memory and the launches around it. No prompt of a user or of a benchmark is seen here, and nothing of it is kept but the
/// choice: every session has caches and states of its own and gives them back.
///
/// A choice moves only after two sets of pairs, one behind the other, were faster by more than their own spread. At the end the whole prompt and every
/// round are compared using two checksums of the output bits. A mismatch or a failed launch restores the initial choices.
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
		var place: Int { [.rounds([128]), .rounds([104]), .prompt].firstIndex(of: self) ?? 3 }
	}

	/// Forms with the same bits; `now` serves. `set` puts another one in its place, between two rounds.
	private struct Choice {
		let name: String
		let leg: Leg
		let options: [String]
		var now: Int
		let set: (Int) -> Void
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

	/// `options[now]` serves already. Every option has to have passed its own comparison.
	static func offer(_ name: String, on leg: Leg, _ options: [String], now: Int = 0, set: @escaping (Int) -> Void) {
		guard enabled, options.count > 1, options.indices.contains(now) else { return }
		// A later offer of the same name takes the place of the first: its launches were chosen after it.
		lock.withLock {
			choices.removeAll { $0.name == name && $0.leg == leg }
			choices.append(Choice(name: name, leg: leg, options: options, now: now, set: set))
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

	/// How much faster `b` is than `a`, in milliseconds, and its spread: the middle three fifths of the pairs' differences.
	private static func gain(_ clock: Clock, _ choice: Choice, _ a: Int, _ b: Int, pairs: Int) throws -> (mean: Double, spread: Double) {
		var differences = [Double]()
		for option in [a, b] {
			choice.set(option)
			_ = try clock.time(choice.leg)
		}
		for p in 0 ..< pairs {
			var times = [0.0, 0.0]
			for side in p % 2 == 0 ? [0, 1] : [1, 0] {
				choice.set(side == 0 ? a : b)
				times[side] = try clock.time(choice.leg)
			}
			differences.append(times[0] - times[1])
		}
		differences.sort()
		let cut = pairs / 5, middle = differences[cut ..< pairs - cut]
		let mean = middle.reduce(0, +) / Double(middle.count)
		// The spread of a trimmed mean comes from the values with the outer ones moved to the border.
		let moved = differences.map { min(max($0, middle.first!), middle.last!) }, center = moved.reduce(0, +) / Double(pairs)
		let variance = moved.reduce(0) { $0 + ($1 - center) * ($1 - center) } / Double(pairs - 1)
		return (mean, variance.squareRoot() * Double(pairs).squareRoot() / Double(middle.count))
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
		typealias Adapter = CBv2SteppableLanguageModelAdapter
		let operations: Int = Adapter.standalonePromptOperations ?? 50, first: Int = Adapter.standalonePromptFirstOperations ?? 50
		var made = [
			choice("submissions ahead of the GPU", .prompt, Adapter.standalonePromptPace, [0, 1, 2, 3, 4]) { Adapter.standalonePromptPace = $0 },
			choice("operations a command buffer", .prompt, operations, [22, 24, 25, 26, 28, 30, 32, 50]) { Adapter.standalonePromptOperations = $0 },
			choice("operations of the first two submissions", .prompt, first, [4, 8, 16, 50]) { Adapter.standalonePromptFirstOperations = $0 },
		]
		for w in [128, 104, 24] {
			let pace: Int = Plan.widePace[w] ?? 0, short: Int = Plan.shortLayers[w] ?? 0
			made.append(choice("layers ahead of the GPU", .rounds([w]), pace, [1, 2, 3, 4]) { Plan.widePace[w] = $0 })
			made.append(choice("last layers without a wait", .rounds([w]), Plan.freeLayers[w] ?? 1, [0, 1, 2, 4]) { Plan.freeLayers[w] = $0 })
			made.append(choice("first layers in short buffers", .rounds([w]), short, [0, 1, 2, 4]) { Plan.shortLayers[w] = $0 })
			made.append(choice("operations of a short buffer", .rounds([w]), Plan.openingOperations[w] ?? 4, [4, 8, 12]) { Plan.openingOperations[w] = $0 })
		}
		typealias Order = Qwen4ExpLaunchOrder
		made += [
			choice("order: the attention's keys ahead of its query", .rounds([24, 104, 128]), Order.keys, [0, 1]) { Order.keys = $0 },
			choice("order: the shared expert beside the router's choice or the route", .rounds([24, 104, 128]), Order.router, [4, 5, 2, 0, 3]) { Order.router = $0 },
			choice("order: the mixer's injection beside its product", .rounds([24, 104, 128]), Order.inject, [0, 1]) { Order.inject = $0 },
			choice("order: the shared expert's down first", .rounds([24, 104, 128]), Order.sharedDown, [1, 0]) { Order.sharedDown = $0 },
		]
		for w in [128, 104] {
			if Qwen4ExpRoundArrays.passed.contains(w) {
				let again: Bool = Qwen4ExpRoundArrays.served.contains(w)
				made.append(choice("mixers' arrays written again", .rounds([w]), again, [!again]) { on in
					if on { Qwen4ExpRoundArrays.served.insert(w) } else { Qwen4ExpRoundArrays.served.remove(w) }
				})
			}
			if Qwen4ExpGDNWideSplit.canBring {
				let brings: Bool = Qwen4ExpGDNWideSplit.brings.contains(w)
				made.append(choice("recurrence's code a launch ahead", .rounds([w]), brings, [!brings]) { on in
					if on { Qwen4ExpGDNWideSplit.brings.insert(w) } else { Qwen4ExpGDNWideSplit.brings.remove(w) }
				})
			}
		}
		if Qwen4ExpHCFront.Warm.enabled {
			made.append(choice("mixers' code a launch ahead", .rounds([128]), Qwen4ExpHCFront.Warm.serves, [true, false]) { Qwen4ExpHCFront.Warm.serves = $0 })
		}
		let present = Qwen4ExpDecodeCommandBuffers.wideMTP?.operations ?? 0
		if present > 0 {
			made.append(choice("operations a command buffer", .rounds([104, 128]), present, [12, 24, 48]) {
				Qwen4ExpDecodeCommandBuffers.wideMTP = .init(operations: $0, megabytes: 1 << 20)
			})
		}
		return made
	}

	static func run(_ net: Qwen4ExpTextModel) {
		guard enabled, forced || (net.model.layers.count == 40 && Qwen4ExpHCPrefillNax.available), Device.defaultDevice().deviceType == .gpu
		else { return }
		let listed = handover + lock.withLock { choices }
		let given = listed.enumerated().sorted { ($0.element.leg.place, $0.offset) < ($1.element.leg.place, $1.offset) }.map(\.element)
		let sets = Sets(given.map(\.now))
		let offered = given.enumerated().map { i, choice in
			Choice(name: choice.name, leg: choice.leg, options: choice.options, now: choice.now) { option in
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
				for option in choice.options.indices where option != choice.now {
					guard seconds() < budget else { break }
					let first = try gain(clock, choice, best, option, pairs: 6)
					var line = String(format: "%@ %+.3f+-%.3f", choice.options[option], -first.mean, first.spread)
					// Six pairs show what is far off; the others are timed again.
					if first.mean + first.spread > 0 {
						let more = try gain(clock, choice, best, option, pairs: 20)
						line += String(format: ", %+.3f+-%.3f", -more.mean, more.spread)
						if more.mean > max(0.02, 2.5 * more.spread) {
							let again = try gain(clock, choice, best, option, pairs: 20)
							line += String(format: ", %+.3f+-%.3f", -again.mean, again.spread)
							if again.mean > max(0.02, 1.5 * again.spread) { best = option }
						}
					}
					notes.append(line)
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
