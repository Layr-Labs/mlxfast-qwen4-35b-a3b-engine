import Cmlx
import Foundation
import MLX
import MLXLMCommon
import os

/// Default native layer scheduling, adapted from the oMLX
/// Qwen4 decoder loop's early layer submission. No model arithmetic changes.
/// The initial proof scope is singleton text decode/verify on native paged KV;
/// unknown caches, media/position payloads and wider prefill retain old scheduling.
enum Qwen4ExpLayerSubmission {
	static let flag = "DARKBLOOM_QWEN4_LAYER_ASYNC"

	/// Exact multirow steps (`Qwen4ExpMultirow`) submit their layers the
	/// same way; `DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC=0` keeps them on one
	/// final evaluation.
	static let multirowFlag = "DARKBLOOM_QWEN4_MULTIROW_LAYER_ASYNC"

	static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
		environment[flag, default: "1"] == "1"
	}

	/// `DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY=<n>`: submit after every n-th layer
	/// instead of every layer (default 1). Each submission is one MLX
	/// evaluation with its own fixed host cost (events, commit, graph walk);
	/// evaluation order only, never the arithmetic.
	static let everyFlag = "DARKBLOOM_QWEN4_LAYER_ASYNC_EVERY"

	/// What a decided round drops is kept until the next one is handed over (`CBv2MTPGapReorder`), so the next one made its states anew although blocks of
	/// their size lay there: those the decided round had started from. A round that waits for the GPU frees them at its first wait. From `9fea0fb0`
	/// (iwantaname21). `DARKBLOOM_QWEN4_FREE_EARLY=0`: behind the round, as before.
	// Off unless `=1`: Meganpark980320 keeps it off in 4b7741a8, and they time on an M5 Max.
	static let freesEarly = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FREE_EARLY"] == "1"

	static func every(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Int {
		guard let raw = environment[everyFlag]?.trimmingCharacters(in: .whitespacesAndNewlines),
			let value = Int(raw), value >= 1
		else { return 1 }
		return value
	}

	/// Group up to three layers only when the GPU is still behind. An explicit
	/// layer stride (including 1) or `DARKBLOOM_QWEN4_VERIFY_COALESCE=0`
	/// keeps the fixed cadence.
	static let coalesceFlag = "DARKBLOOM_QWEN4_VERIFY_COALESCE"

	/// `maximumRows` is 1 except on exact multirow targets, whose decode and
	/// cohort verify rows keep their one-request arithmetic: only the
	/// enqueue points move.
	static func plan(
		batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
		caches: [any CBv2AttendingLayerCache], maximumRows: Int = 1, verifyLayers: Int = 0,
		environment: [String: String] = Qwen4ExpEnvironment.snapshot
	) -> Plan? {
		let rowLimit = environment[multirowFlag, default: "1"] == "0" ? 1 : maximumRows
		let wide = batchSize == 1 && sequenceWidth >= 16 && Qwen4ExpWideWindow.layerAsync
			&& sequenceWidth == Qwen4ExpWideWindow.rows
		guard enabled(environment: environment), (1 ... max(1, rowLimit)).contains(batchSize),
			(1 ... 6).contains(sequenceWidth) || wide, !hasEmbeddings, !hasPositions, !caches.isEmpty
		else { return nil }
		let native = caches.compactMap { $0 as? PagedLayerCache }
		guard native.count == caches.count,
			native.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
		else { return nil }
		// The 32-row copied verify (`wide`) is far behind the host for every
		// layer: group up to three layers there too
		// (`DARKBLOOM_QWEN4_WIDE_VERIFY_COALESCE=0` keeps one per layer).
		let coalesce = verifyLayers > 4 && batchSize == 1
			&& ((2 ... 4).contains(sequenceWidth)
				|| (wide && environment["DARKBLOOM_QWEN4_WIDE_VERIFY_COALESCE", default: "1"] == "1"))
			&& environment[everyFlag] == nil && environment[coalesceFlag, default: "1"] == "1"
			&& CBv2DeferredHostFill.current == nil && Device.defaultDevice().deviceType == .gpu
		return Plan(
			batchSize: batchSize, sequenceWidth: sequenceWidth, caches: native,
			every: every(environment: environment), verifyLayers: coalesce ? verifyLayers : 0)
	}

	final class Plan {
		let batchSize: Int
		let sequenceWidth: Int
		let caches: [PagedLayerCache]
		let every: Int
		private var layersSinceSubmit = 0

		// Encode the first wide layers in small commands, so the GPU starts on
		// their heads while the host still encodes. The second layer is one of
		// them: 104 rows of layer 0 are done before the host has encoded all of
		// layer 1. Later layers overlap the packets already in flight.
		// `DARKBLOOM_QWEN4_WIDE_FIRST_FOUR=<layers>` (default 2, 0: none).
		private static let shortLayers =
			Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FIRST_FOUR"].flatMap { Int($0) } ?? 2
		private var shortSubmissions = 0
		/// Operations in such a command: `DARKBLOOM_QWEN4_WIDE_OPEN_OPS`, 1 to 25; eight as in `8186082a` (patternrecognition9-del). At 128 rows a layer
		/// keeps the GPU busy for longer and the host stays ahead of it with 25: `DARKBLOOM_QWEN4_WIDE_OPEN_OPS_128`.
		/// At 24 and 104 rows twelve, as in `9fea0fb0` (iwantaname21): twelve are faster than eight there, 16 and more slower than twelve.
		/// `DARKBLOOM_QWEN4_WIDE_OPEN_OPERATIONS=<n>`: n at every width, 8 as before.
		private static let shortOperations = operations("") ?? opening ?? 12
		// A declaration of its own: behind a comma, Swift 6.4 gives it the default of the first one, 8.
		private static let shortOperations128 = operations("_128") ?? operations("") ?? opening ?? 25
		private static let opening: Int? = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_OPEN_OPERATIONS"].flatMap { Int($0) }.map { min(max($0, 1), 25) }
		private static func operations(_ name: String) -> Int? {
			Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_OPEN_OPS" + name].flatMap { Int($0) }.map { min(max($0, 1), 25) }
		}

		// Rounds of 104 and 128 rows: a buffer is free again only once its command buffer is done, and the host runs far ahead of the GPU. So it can
		// hand over every layer by itself and wait for the one this many before it: the next layers then get the memory of finished ones. The
		// launches and their order stay.
		// From submission d1c74287-5120-4238-9659-1276a1e9d8ea (Meganpark980320). Two layers; `DARKBLOOM_QWEN4_WIDE_PACE=1...8`: that many, `=0`: no wait.
		private static let pace: Int = {
			let set = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PACE"] ?? "on"
			if set == "on" { return 2 }
			return Int(set).flatMap { (1 ... 8).contains($0) ? $0 : nil } ?? 0
		}()
		/// The layers at the end that run on without a wait, by the rows of the round: 4 at 24 rows as in submission d2cf0b17 (patternrecognition9-del),
		/// 0 at 104 and 128 as in their cb73d714, where the last layer waits too and `pace` layers still run then. `DARKBLOOM_QWEN4_WIDE_PACE_FREE=<layers>`: that many at every width;
		/// `DARKBLOOM_QWEN4_WIDE_PACE_FREE_24`, `_104`, `_128`: at that one.
		private static let freeLayers: [Int: Int] = {
			func given(_ name: String) -> Int? { Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PACE_FREE" + name].flatMap { Int($0) } }
			var free = [Int: Int]()
			for rows in [24, 104, 128] { free[rows] = given("_\(rows)") ?? given("") ?? (rows == 24 ? 4 : 0) }
			return free
		}()
		/// Rounds of 24 rows wait the same way. `DARKBLOOM_QWEN4_WIDE_PACE_24=0`: they do not.
		private static let narrow = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_PACE_24"] != "0"
		private var ahead: [MLXArray] = []
		/// Runs once, in front of the first wait: the host has time there (`freesEarly`).
		var beforeFirstWait: (() -> Void)?
		private let paced: Bool
		private let free: Int
		private var failed = false
		private var verifyLayersLeft: Int
		private var recent: (MLXArray?, MLXArray?, MLXArray?, MLXArray?) = (nil, nil, nil, nil)
		private let sharedFaultCache: PagedLayerCache?

		init(
			batchSize: Int = 1, sequenceWidth: Int, caches: [PagedLayerCache], every: Int = 1,
			verifyLayers: Int = 0
		) {
			self.batchSize = batchSize
			self.sequenceWidth = sequenceWidth
			self.caches = caches
			self.every = max(1, every)
			self.verifyLayersLeft = verifyLayers
			free = Self.freeLayers[sequenceWidth] ?? 0
			paced = Self.pace > 0 && verifyLayers > 0 && (sequenceWidth == 104 || sequenceWidth == 128 || sequenceWidth == 24 && Self.narrow)
			// Pool identity is fixed. Each pool shares a single write-fault latch.
			if verifyLayers > 0, let first = caches.first,
				caches.allSatisfy({ $0.poolIdentity == first.poolIdentity })
			{
				sharedFaultCache = first
			} else {
				sharedFaultCache = nil
			}
		}

		private var healthy: Bool {
			if let sharedFaultCache { return !sharedFaultCache.qwen4HasWriteFault }
			return caches.allSatisfy { !$0.qwen4HasWriteFault }
		}

		/// MLX reports an error once, so with the pace the final checked evaluation would no longer see it.
		/// The engine reads this flag right after the forward, before any token.
		private func gaveUp(_ error: any Error) {
			failed = true
			if paced { _ = caches.first?.qwen4RefuseWindow("a layer of a wide round failed: \(error)") }
		}

		/// Enqueue the current valid layer or let the next one consume it. The
		/// engine continues to own final evaluation roots, recurrent commit,
		/// page fences and retirement.
		@discardableResult
		func submit(_ hidden: MLXArray, paired: MLXArray? = nil) -> Bool {
			guard !failed else { return false }
			layersSinceSubmit += 1
			guard layersSinceSubmit >= every else { return false }
			var isLast = false
			if verifyLayersLeft > 0 {
				verifyLayersLeft -= 1
				isLast = verifyLayersLeft == 0
				// Keep the first four submissions and the final one. If even
				// the oldest of four submitted branches is unfinished, three
				// newer submissions are queued behind it. Check once per
				// boundary, never wait. A ready branch or probe error submits.
				if verifyLayersLeft > 0, layersSinceSubmit < 3, !paced, let oldest = recent.0 {
					var ready = false
					if _mlx_array_is_available(&ready, oldest.ctx) == 0 && !ready { return false }
				}
			}
			layersSinceSubmit = 0
			guard hidden.ndim == 3, hidden.dim(0) == batchSize,
				hidden.dim(1) == sequenceWidth, healthy
			else { return false }
			// Chained decode can reference unfilled host-backed PLE inputs.
			// Drain registered fills, but leave the engine's scope OPEN so
			// later layers can register more. Never submit a stale placeholder.
			CBv2DeferredHostFill.resolveBeforeEvaluation()
			guard healthy else { return false }
			do {
				try withError { error in
					if let paired, paired.ndim == 3, paired.shape3 == hidden.shape3,
						paired.dtype == hidden.dtype
					{
						// Both independent four-row MoEs enter the same command buffer.
						asyncEval([hidden, paired])
					} else if shortSubmissions < Self.shortLayers, sequenceWidth >= 24,
						Device.defaultDevice().deviceType == .gpu,
						sequenceWidth == 24 || sequenceWidth == 104 || sequenceWidth == 128
					{
						shortSubmissions += 1
						GPU.withCommandBufferLimits(.init(operations: sequenceWidth == 128 ? Self.shortOperations128 : Self.shortOperations, megabytes: 1 << 20)) {
							asyncEval([hidden])
						}
					} else {
						asyncEval([hidden])
					}
					try error.check()
				}
				if isLast, paired == nil, sequenceWidth >= 24, CBv2EdgeCuts.wake {
					CBv2MTPCopyPrefixScope.adjacent?.lastLayer = hidden
				}
			} catch {
				// Stop early submissions on this plan. The engine retains the
				// original roots for its final checked evaluation.
				gaveUp(error)
				return false
			}
			if verifyLayersLeft > 0 {
				recent = (recent.1, recent.2, recent.3, hidden)
			}
			if paced {
				ahead.append(hidden)
				// Submitted already, so this only waits.
				if ahead.count > Self.pace, verifyLayersLeft >= free {
					if let run = beforeFirstWait {
						beforeFirstWait = nil
						run()
					}
					let done = ahead.removeFirst()
					do {
						try withError { error in
							eval(done)
							try error.check()
						}
					} catch { gaveUp(error) }
				}
			}
			Qwen4ExpLayerSubmissionInvocation.record(width: sequenceWidth)
			return true
		}
	}
}

/// Numeric path witness. It contains no prompt, token, tensor or user content.
public enum Qwen4ExpLayerSubmissionInvocation {
	private static let lock = NSLock()
	private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4LayerSubmission")
	private static let diagnoseFirst =
		Qwen4ExpEnvironment.snapshot[
			"DARKBLOOM_QWEN4_LAYER_ASYNC_DIAGNOSTICS"] == "1"
	nonisolated(unsafe) private static var calls = 0
	static func record(width: Int) {
		let first = lock.withLock {
			calls += 1
			return calls == 1
		}
		if first && diagnoseFirst {
			// Numeric enqueue witness only. Completed output/state and request
			// semantics still require their independent qualification gates.
			logger.info(
				"qwen4_layer_async first_submitted_layer=1 width=\(width, privacy: .public)")
		}
	}
	public static func snapshot() -> Int { lock.withLock { calls } }
}
