// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The last layer of a long prompt forward on 64 rows instead of 128 to 512.
///
/// Of that layer the cache keeps the keys, values and index keys of every row,
/// and the output head reads the last row of the stream. So its query
/// projection, output projection, feed-forward mixer, router, shared expert and
/// the final mixer need the last row only. They already ran on the last 128 or
/// 320 rows: fewer rows would make MLX cut K elsewhere and round differently.
/// The products here cut K as MLX does at 512 rows whatever their own row count,
/// and the last row's eight experts run once, on 16 copies of it (the rows of
/// one matrix-unit tile).
///
/// Every value the cache takes and every row of the earlier layers is computed as
/// before. Only the last of the returned rows holds the stream's values.
///
/// At load, on the last layer's own weights, the last row of the query, of the
/// router, of the shared expert's gate and behind the final mixer are compared bit
/// for bit with the same rows of MLX's 512-row window; one difference, a failed
/// launch or a lost race keeps the 128 and 320 rows. Kill: `DARKBLOOM_QWEN4_LAST_LAYER_64=0`.
///
/// Of those 64 rows only the last one is read. The query, the output projection and the
/// mixer's down make that row alone, on the normal cores, adding in the matrix unit's
/// order (`lastRowKernel`); the rows above it are zeros. The query then no longer waits
/// for the matrix units the keys and values use at the same time. At load the three
/// products are compared bit for bit with the 64-row ones; one difference keeps those.
/// Kill: `DARKBLOOM_QWEN4_LAST_ROW_CORES=0`.
enum Qwen4ExpPromptLastRow {
	static let rows = 64
	private static let copies = 16
	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LAST_LAYER_64")
	private static let coresEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LAST_ROW_CORES")

	/// An 8-bit affine bank `[N, K]` as stored.
	fileprivate struct Bank {
		let arrays: [MLXArray]
		let outputs: Int
		let inputs: Int
		let group: Int

		init?(_ linear: Linear?, outputs: Int, inputs: Int, group: Int) {
			guard let q = linear as? QuantizedLinear,
				ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
				q.bias == nil, q.globalScale == nil, q.mode == .affine, q.bits == 8,
				q.groupSize == group, let biases = q.biases, q.weight.dtype == .uint32,
				q.weight.shape == [outputs, inputs / 4], q.scales.dtype == .bfloat16,
				q.scales.shape == [outputs, inputs / group], biases.dtype == .bfloat16,
				biases.shape == q.scales.shape
			else { return nil }
			arrays = [q.weight, q.scales, biases]
			self.outputs = outputs
			self.inputs = inputs
			self.group = group
		}
		var shared: CBv2Qwen4SharedGateUp.Bank { (arrays[0], arrays[1], arrays[2]) }
	}

	/// The banks of the served layer. One value serves a whole forward.
	struct Entry {
		fileprivate let layer: Qwen4ExpDecoderLayer
		fileprivate let attention: Qwen4ExpAttention
		fileprivate let query: Bank
		fileprivate let output: Bank
		fileprivate let mixDown: Bank
		fileprivate let mixInject: Bank
		fileprivate let router: MLXArray
		fileprivate let gate: Bank
		fileprivate let up: Bank
		fileprivate let down: Bank
		fileprivate let sharedGate: Bank
		fileprivate let experts: (gateUp: Qwen4ExpSparseMoePrefill.Bank, down: Qwen4ExpSparseMoePrefill.Bank)

		fileprivate init?(_ layer: Qwen4ExpDecoderLayer) {
			let (block, mixer) = (layer.mlp, layer.mlpHyperConnection)
			guard let attention = layer.selfAttn,
				let query = Bank(attention.qProj, outputs: 8192, inputs: 2048, group: 64),
				let output = Bank(attention.oProj, outputs: 2048, inputs: 4096, group: 64),
				mixer.hcCount == 4, mixer.hiddenSize == 2048,
				mixer.hcNorm.groupSize == 2048, mixer.hcNorm.dimensions == 8192,
				let mixDown = Bank(
					mixer.inputMixWeightDown, outputs: 256, inputs: 8192, group: 64),
				let mixInject = Bank(mixer.blockInjectWeight, outputs: 4, inputs: 8192, group: 64),
				ObjectIdentifier(type(of: block.gate)) == ObjectIdentifier(Linear.self),
				block.gate.bias == nil, block.gate.weight.dtype == .bfloat16,
				block.gate.weight.shape == [256, 2048],
				block.numExperts == 256, block.topK == 8, block.normTopkProb,
				let gate = Bank(
					block.sharedExpert.gateProj, outputs: 512, inputs: 2048, group: 128),
				let up = Bank(block.sharedExpert.upProj, outputs: 512, inputs: 2048, group: 128),
				let down = Bank(
					block.sharedExpert.downProj, outputs: 2048, inputs: 512, group: 128),
				let sharedGate = Bank(block.sharedExpertGate, outputs: 1, inputs: 2048, group: 64),
				let experts = Qwen4ExpSparseMoePrefill.expertBanks(block.switchMLP),
				experts.gateUp.weight.shape == [256, 1024, 256],
				experts.down.weight.shape == [256, 2048, 64]
			else { return nil }
			self.layer = layer
			self.attention = attention
			self.query = query
			self.output = output
			self.mixDown = mixDown
			self.mixInject = mixInject
			router = block.gate.weight
			self.gate = gate
			self.up = up
			self.down = down
			self.sharedGate = sharedGate
			self.experts = experts
		}
	}

	private static let lock = NSLock()
	nonisolated(unsafe) private static var served: (entry: Entry, stream: StreamOrDevice)?
	/// `lastRow` serves: every form gives the same last row, so a forward may see either.
	nonisolated(unsafe) private static var coresServe = false
	private static var onCores: Bool { lock.withLock { coresServe } }

	// MARK: Serving

	/// The plan of the window `x` `[1, L, 2048]` if this attention is the served
	/// one. Taken once a forward: `query` and `output` must not disagree.
	static func plan(_ attention: Qwen4ExpAttention, _ x: MLXArray) -> Entry? {
		guard x.ndim == 3, x.dim(0) == 1, x.dim(1) > rows, x.dtype == .bfloat16,
			let now = lock.withLock({ served }), now.entry.attention === attention,
			now.stream == .default
		else { return nil }
		return now.entry
	}

	/// The query rows of the window: the last one or the last 64, zeros above them.
	static func query(_ e: Entry, _ x: MLXArray) -> MLXArray {
		if onCores { return Qwen4ExpAttentionRows.tail(x, rows: 1) { lastRow($0, e.query, rows: 1) } }
		return Qwen4ExpAttentionRows.tail(x, rows: rows) { product($0, e.query) }
	}

	/// The output projection of the last 64 gated rows.
	static func output(_ e: Entry, _ gated: MLXArray) -> MLXArray {
		if onCores { return lastRow(gated, e.output, rows: rows) }
		return product(gated[0..., (gated.dim(1) - rows)..., 0...], e.output)
	}

	/// The plan behind an attention output of 64 rows of a longer window: only
	/// `output` makes one, so the layer has its banks whatever is served by now.
	static func plan(_ layer: Qwen4ExpDecoderLayer, branch: MLXArray, hyper: MLXArray) -> Entry? {
		guard branch.dim(1) == rows, hyper.dim(1) > rows else { return nil }
		return Entry(layer)
	}

	/// The layer behind its attention, as a residual of 64 rows.
	static func finish(
		_ e: Entry, branch: MLXArray, hyper: MLXArray, injection: MLXArray,
		first: (branch: MLXArray, injection: MLXArray)?
	) -> Qwen4ExpDecoderLayer.Residual {
		let start = hyper.dim(1) - rows
		func last(_ x: MLXArray) -> MLXArray { x[0..., start..., 0...] }
		let mixer = e.layer.mlpHyperConnection
		let (kept, inject) = (Qwen4ExpHCFused.lastRows(rows, of: hyper) ?? last(hyper), last(injection))
		let plan = Qwen4ExpHCFused.PrefillPlan(hidden: 2048, hcCount: 4)
		let hidden: MLXArray
		let normed: MLXArray
		if let first {
			let (b, i) = (last(first.branch), last(first.injection))
			if let both = Qwen4ExpHCFused.normalizeDoubleInject(
				plan, hyper: kept, first: (b, i), second: (branch, inject), norm: mixer.hcNorm,
				minimumTokens: rows)
			{
				(hidden, normed) = both
			} else {
				(hidden, normed) = Qwen4ExpHCFused.normalize(
					plan, hyper: e.layer.materialize(.pending(branch: b, hyper: kept, injection: i)),
					pending: (branch, inject), norm: mixer.hcNorm)
			}
		} else {
			(hidden, normed) = Qwen4ExpHCFused.normalize(
				plan, hyper: kept, pending: (branch, inject), norm: mixer.hcNorm)
		}
		let (mixed, next) = project(e, normed)
		return .pending(
			branch: padded(experts(e, mixed), widths: [0, .init((rows - copies, 0)), 0]),
			hyper: hidden, injection: next)
	}

	/// The final mixer's 64 rows as the output head takes them: more rows than it reads.
	static func headRows(_ mixed: MLXArray) -> MLXArray {
		padded(mixed, widths: [0, .init((Qwen4ExpPromptTailHead.rows + 1 - rows, 0)), 0])
	}

	private static func project(_ e: Entry, _ normed: MLXArray) -> (MLXArray, MLXArray) {
		let mixer = e.layer.mlpHyperConnection
		let down = onCores
			? lastRow(normed, e.mixDown, parts: 4, rows: rows) : product(normed, e.mixDown, parts: 4)
		let raw = CBv2Qwen4HCInjectDirect.launch(
			x: normed.reshaped([rows, 8192]), weight: e.mixInject.arrays[0],
			scales: e.mixInject.arrays[1], biases: e.mixInject.arrays[2], partitions: 32)!
			.reshaped([1, rows, 4])
		let act = Qwen4ExpHCPrefillNax.scaledSilu(down, hcCount: 4)
		if let up = Qwen4ExpHCPrefillNax.bank(
			mixer.inputMixWeightUp, tokens: rows, rows: 256, hidden: 2048, hcCount: 4)
		{
			return Qwen4ExpHCPrefillNax.upTail(
				act, up: up, normed: normed, injectRaw: raw, hidden: 2048)
		}
		// `Qwen4ExpGatedResidual.projectCanonical`'s tail.
		let weights = sigmoid(Qwen4ExpAffineQMM.apply(mixer.inputMixWeightUp, act))
			.reshaped([1, rows, 4, 2048])
		return (
			Qwen4ExpActivation.keep(
				(weights * normed.reshaped([1, rows, 4, 2048])).mean(axis: -2)),
			Qwen4ExpActivation.keep(2.0 * sigmoid(raw / Float(4)))
		)
	}

	/// The sparse block of the last of 64 rows, 16 times.
	private static func experts(_ e: Entry, _ x: MLXArray) -> MLXArray {
		let flat = x.reshaped([rows, 2048])
		// The shared expert reads only `x`: its gate/up beside the router, its
		// down beside the top 8.
		let act = CBv2Qwen4SharedGateUp.launch(
			x: flat, gate: e.gate.shared, up: e.up.shared, groupSize: 128, partitions: 4,
			tileRows: 32)!
		let sharedGate = gateRows(e, flat)
		let sharedY = product(act, e.down)
		let logits = depends(input: routerRows(e, flat), dependencies: [act, sharedGate])
		let route = Qwen4ExpPrefillMoE.route(logits: logits)
		let ids = depends(input: route.expertIDs, dependencies: [sharedY])
		let plan = oneRow(
			[ids[(rows - 1)..., 0...].reshaped([8])], template: [("C", copies)],
			grid: (8 * copies, 1, 1), threadGroup: (8 * copies, 1, 1),
			outputShapes: [[8 * copies], [32], [1]], outputDTypes: [.uint32, .uint32, .uint32])
		// One tile an expert, every sorted row the same row of `x`.
		let schedule = Qwen4ExpPrefillMoENax.schedule(tokens: copies)
		let sorted = Qwen4ExpPrefillMoE.Sorted(
			ids: plan[0], inverse: inverse, rowMap: firstRow, tiles: plan[1], tileCount: plan[2],
			tileRows: schedule.tileRows, maxTiles: 8)
		func run(_ x: MLXArray, _ bank: Qwen4ExpSparseMoePrefill.Bank, gated: Bool) -> MLXArray {
			Qwen4ExpPrefillMoENax.launch(
				x: x, sorted: sorted, rowMap: gated ? firstRow : nil, weight: bank.weight,
				scales: bank.scales, biases: bank.biases, swiGLU: gated, schedule: schedule)
		}
		let down = run(
			run(flat[(rows - 1)..., 0...], e.experts.gateUp, gated: true), e.experts.down,
			gated: false)
		let sortedOutputs = MLX.squeezed(down, axis: -2)
		let weights = contiguous(
			broadcast(route.routeScores[(rows - 1)..., 0...], to: [copies, 8]))
		let (keptGate, keptY) = (
			sharedGate[(rows - copies)..., 0...], sharedY[0..., (rows - copies)..., 0...]
		)
		return Qwen4ExpMoEPrefillCombine.apply(
			sortedOutputs: sortedOutputs, inverseOrder: inverse, weights: weights,
			sharedGate: keptGate, sharedY: keptY, outputShape: [1, copies, 2048])
			?? Qwen4ExpFusions.sharedExpertCombine(
				weightedExpertUnsort(
					sortedOutputs: sortedOutputs, inverseOrder: inverse, weights: weights
				).reshaped([1, copies, 2048]), keptGate.reshaped([1, copies, 1]), keptY)
	}

	/// Called here whatever `Qwen4ExpPromptOneLaunch` serves, so `prepare` compares them itself.
	private static func routerRows(_ e: Entry, _ flat: MLXArray) -> MLXArray {
		Qwen4ExpPromptOneLaunch.product(
			flat, weight: e.router, parts: 2, tileRows: 2, tileColumns: 2)
	}

	private static func gateRows(_ e: Entry, _ flat: MLXArray) -> MLXArray {
		Qwen4ExpPromptOneLaunch.oneColumn(flat, e.sharedGate.arrays)
	}

	/// Copy t of the row's k-th expert is sorted row `16 k + t`.
	nonisolated(unsafe) private static let inverse = MLXArray(
		(0 ..< copies).flatMap { t in (0 ..< 8).map { UInt32($0 * copies + t) } })

	/// Every sorted row reads the one row.
	nonisolated(unsafe) private static let firstRow = MLXArray(
		[UInt32](repeating: 0, count: 8 * copies))

	/// `x` (64 rows of K values) times `bank`, K in `parts`; `[1, 64, N]`.
	private static func product(_ x: MLXArray, _ bank: Bank, parts: Int = 1) -> MLXArray {
		let (tm, tn) = parts == 1 ? (2, 1) : (1, 1)
		let threads = 32 * parts * tm * tn
		let arrays: [MLXArray] = [x.reshaped([rows, bank.inputs])] + bank.arrays
		return kernel(
			arrays,
			template: [
				("T", DType.bfloat16), ("K", bank.inputs), ("N", bank.outputs), ("G", bank.group),
				("PARTS", parts), ("SM", 32), ("TM", tm), ("TN", tn),
			],
			grid: (threads * (bank.outputs / (32 * tn)), rows / (32 * tm), 1),
			threadGroup: (threads, 1, 1), outputShapes: [[1, rows, bank.outputs]],
			outputDTypes: [.bfloat16])[0]
	}

	/// The last row of `x` `[1, L, K]` times `bank` as `product` gives it; `[1, rows, N]`, zeros above it.
	private static func lastRow(_ x: MLXArray, _ bank: Bank, parts: Int = 1, rows: Int) -> MLXArray {
		let arrays: [MLXArray] = [x[0..., (x.dim(1) - 1)..., 0...].reshaped([bank.inputs])] + bank.arrays
		return lastRowKernel(
			arrays,
			template: [
				("T", DType.bfloat16), ("K", bank.inputs), ("N", bank.outputs), ("G", bank.group),
				("PARTS", parts), ("ROWS", rows),
			],
			grid: (bank.outputs * parts, 1, 1), threadGroup: (32, 1, 1),
			outputShapes: [[1, rows, bank.outputs]], outputDTypes: [.bfloat16])[0]
	}

	// MARK: Load

	/// `lastRow` against `product` on the three banks it serves, the zeros above the row included.
	private static func checkCores(_ e: Entry, _ fault: ErrorBox) throws -> String? {
		for (b, (name, bank, parts)) in [
			("query", e.query, 1), ("output", e.output, 1), ("mixer down", e.mixDown, 4),
		].enumerated() {
			for (i, scale) in [Float(0.5), 1, 4, 16, 0.05, 0.002].enumerated() {
				let x = (MLXRandom.normal(
					[1, rows, bank.inputs], key: MLXRandom.key(UInt64(0x4C53_0000 + 16 * b + i))) * scale)
					.asType(.bfloat16)
				let want = product(x, bank, parts: parts)[0..., (rows - 1)..., 0...]
				let (one, all) = (
					lastRow(x, bank, parts: parts, rows: 1), lastRow(x, bank, parts: parts, rows: rows)
				)
				try fault.check()
				guard
					try Qwen4ExpGDNPrefill.sameBits(
						[one, all],
						[want, padded(want, widths: [0, .init((rows - 1, 0)), 0])])
				else { return "DIFFERENT: \(name), inputs \(i)" }
			}
		}
		return nil
	}

	/// Today's launches of what `output`, `finish` and the final mixer compute, from
	/// the gated attention rows. `tail`: on the rows they serve; else all 512.
	private static func reference(
		_ e: Entry, _ mixer: Qwen4ExpGatedResidual, gated: MLXArray, hyper: MLXArray,
		injection: MLXArray, first: (branch: MLXArray, injection: MLXArray)?, tail: Bool
	) -> MLXArray {
		let (width, keep) = (hyper.dim(1), Qwen4ExpLastLayerTail.tailRows)
		let from = tail ? width - Qwen4ExpAttentionRows.outputRows : 0
		func last(_ x: MLXArray) -> MLXArray { from == 0 ? x : x[0..., from..., 0...] }
		let branch = Qwen4ExpAffineQMM.apply(
			e.attention.oProj, last(gated), tile: e.attention.tileOutProjection ? true : nil)
		let hc = e.layer.mlpHyperConnection
		let hidden: MLXArray
		let mixed: MLXArray
		let next: MLXArray
		if let first,
			let both = hc.injectTwoThenProject(
				firstBranch: last(first.branch), firstInjection: last(first.injection),
				secondBranch: branch, secondInjection: last(injection), hyper: last(hyper))
		{
			(hidden, mixed, next) = both
		} else {
			let before = first.map {
				e.layer.materialize(
					.pending(
						branch: last($0.branch), hyper: last(hyper), injection: last($0.injection)))
			}
			(hidden, mixed, next) = hc.injectThenProject(
				branch: branch, hyper: before ?? last(hyper), injection: last(injection))
		}
		let moe =
			tail
			? e.layer.routedMLP(
				mixed, tailRows: keep, replicateLastRow: Qwen4ExpLastLayerTail.oneRowMoEVerified)
			: e.layer.routedMLP(mixed)
		let start = tail ? mixed.dim(1) - keep : 0
		return mixer.mix(
			e.layer.materialize(
				.pending(
					branch: moe[0..., start..., 0...], hyper: hidden[0..., start..., 0...],
					injection: next[0..., start..., 0...])))
	}

	/// Behind the checks of the 128 and 320 rows this replaces.
	static func prepare(_ layer: Qwen4ExpDecoderLayer?, _ mixer: Qwen4ExpGatedResidual) {
		lock.withLock { (served, coresServe) = (nil, false) }
		guard enabled, let layer, Qwen4ExpLastLayerTail.tail320Verified,
			Qwen4ExpPromptTailHead.enabledInProcess, Qwen4ExpHCPrefillNax.available,
			Qwen4ExpPrefillMoENax.gemmEnabled, Qwen4ExpPrefillMoE.routerEnabled,
			Qwen4ExpFusions.isEnabled, Qwen4ExpSharedSwiGLU.enabled(),
			Device.defaultDevice().deviceType == .gpu, let e = Entry(layer)
		else { return }
		let start = DispatchTime.now().uptimeNanoseconds
		CBv2DeferredHostFill.resolveBeforeEvaluation()
		var note = "a launch failed"
		let ok =
			(try? withError { fault -> Bool in
				func noise(_ columns: Int, _ seed: Int, _ scale: Float) -> MLXArray {
					(MLXRandom.normal([1, 512, columns], key: MLXRandom.key(UInt64(seed))) * scale)
						.asType(.bfloat16)
				}
				func gates(_ seed: Int) -> MLXArray {
					(sigmoid(MLXRandom.normal([1, 512, 4], key: MLXRandom.key(UInt64(seed)))) * 2)
						.asType(.bfloat16)
				}
				func ours(
					_ gated: MLXArray, _ hyper: MLXArray, _ injection: MLXArray,
					_ first: (branch: MLXArray, injection: MLXArray)?
				) -> MLXArray {
					mixer.mix(
						layer.materialize(
							finish(
								e, branch: output(e, gated), hyper: hyper, injection: injection,
								first: first)))
				}
				func lastRow(_ x: MLXArray) -> MLXArray { x[0..., (x.dim(1) - 1)..., 0...] }
				var race = [
					(MLXArray, MLXArray, MLXArray, (branch: MLXArray, injection: MLXArray))
				]()
				for (i, scale) in [Float(0.5), 0.5, 1, 4, 16, 0.05].enumerated() {
					let seed = 0x4C52_0000 + 16 * i
					let (x, gated) = (noise(2048, seed, scale), noise(4096, seed + 1, scale))
					let (hyper, branch) = (noise(8192, seed + 2, scale), noise(2048, seed + 3, scale))
					let (inject, inject0) = (gates(seed + 4), gates(seed + 5))
					let q = query(e, x)
					let two = (branch: branch, injection: inject0)
					let last64 = x[0..., (512 - rows)..., 0...].reshaped([rows, 2048])
					let got = [
						q, ours(gated, hyper, inject, two), ours(gated, hyper, inject, nil),
						routerRows(e, last64).reshaped([1, rows, 256]),
						gateRows(e, last64).reshaped([1, rows, 1]),
					]
					let want = [
						Qwen4ExpAffineQMM.apply(e.attention.qProj, x),
						reference(
							e, mixer, gated: gated, hyper: hyper, injection: inject, first: two,
							tail: false),
						reference(
							e, mixer, gated: gated, hyper: hyper, injection: inject, first: nil,
							tail: false),
						layer.mlp.gate(x),
						Qwen4ExpAffineQMM.apply(layer.mlp.sharedExpertGate, x),
					]
					try fault.check()
					let names = ["query", "two injections", "one injection", "router", "shared gate"]
					for (k, name) in names.enumerated() {
						guard
							try Qwen4ExpGDNPrefill.sameBits(
								[lastRow(got[k])], [lastRow(want[k])])
						else {
							note = "DIFFERENT: \(name), inputs \(i)"
							return false
						}
					}
					if i < 3 { race.append((gated, hyper, inject, two)) }
				}
				try fault.check()
				note = "lost its race"
				let faster = try Qwen4ExpKernelChoice.preferAlternative(
					"prompt last layer 64 rows", outputs: 1
				) { alternative, i in
					let (gated, hyper, inject, two) = race[i]
					return [
						alternative
							? ours(gated, hyper, inject, two)
							: reference(
								e, mixer, gated: gated, hyper: hyper, injection: inject,
								first: two, tail: true)
					]
				}
				try fault.check()
				return faster
			}) ?? false
		let active = StreamOrDevice.default
		if ok { lock.withLock { served = (e, active) } }
		var cores = "off"
		if ok, coresEnabled {
			do {
				if let fault = try withError({ try checkCores(e, $0) }) {
					cores = "off, \(fault)"
				} else {
					cores = "bit-identical, served"
					lock.withLock { coresServe = true }
				}
			} catch { cores = "off, a launch failed" }
		}
		let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
		FileHandle.standardError.write(
			Data(
				("[qwen4-prompt-last-row] last layer on 64 rows: "
					+ (ok ? "bit-identical, served" : "off, \(note)")
					+ "; its last row on the normal cores: \(cores)" + String(format: "; %.0f ms\n", ms))
					.utf8))
	}

	// MARK: Kernels

	/// TM x TN tiles of SM rows by 32 columns a threadgroup, PARTS SIMD groups a tile.
	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_prompt_last_row", inputNames: ["x", "w", "scales", "biases"],
		outputNames: ["y"],
		source: """
using Frag = typename BaseNAXFrag::template dtype_frag_t<T>;
constexpr uint Q = uint(K / PARTS), H = uint(SM * TM), W = uint(32 * TN), FM = uint(SM / 16);
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg / uint(PARTS), part = sg % uint(PARTS);
const uint dm = (t / uint(TN)) * uint(SM), dn = (t % uint(TN)) * 32u;
const uint m0 = threadgroup_position_in_grid.y * H + dm;
const uint n0 = threadgroup_position_in_grid.x * W + dn;
const short2 co = BaseNAXFrag::get_coord();
const uint cx = uint(co.x), cy = uint(co.y);
const device uchar* bytes = (const device uchar*)w;
NAXTile<float, SM / 16, 2> tile;
tile.clear();
const uint from = part * Q;
float4 s = 0.0f, b = 0.0f;
#pragma clang loop unroll_count(4)
for (uint off = from; off < from + Q; off += 16u) {
  if (off % uint(G) == 0u) {
    _Pragma("clang loop unroll(full)") for (uint q = 0; q < 4u; ++q) {
      const uint g = (n0 + (q >> 1u) * 16u + (q & 1u) * 8u + cy) * uint(K / G) + off / uint(G);
      s[q] = float(scales[g]);
      b[q] = float(biases[g]);
    }
  }
  Frag right[2];
  _Pragma("clang loop unroll(full)") for (uint q = 0; q < 4u; ++q) {
    const uint at = (n0 + (q >> 1u) * 16u + (q & 1u) * 8u + cy) * uint(K) + off + cx;
    const float4 code = float4(*(const device uchar4*)(bytes + at));
    for (uint c = 0; c < 4u; ++c) right[q >> 1u][4u * (q & 1u) + c] = static_cast<T>(s[q] * code[c] + b[q]);
  }
  _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; ++i) {
    Frag left;
    _Pragma("clang loop unroll(full)") for (uint v = 0; v < 2u; ++v) {
      const vec<T, 4> row = *(const device vec<T, 4>*)(x + (m0 + i * 16u + cy + v * 8u) * uint(K) + off + cx);
      for (uint c = 0; c < 4u; ++c) left[4u * v + c] = row[c];
    }
    BaseNAXFrag::mma(tile.frag_at(i, 0), tile.frag_at(i, 1), left, metal::bool_constant<false>{},
        right[0], right[1], metal::bool_constant<true>{});
  }
}
threadgroup float park[PARTS > 1 ? (PARTS - 1) * SM * TM * 32 * TN : 1];
if (PARTS > 1) {
  if (part > 0u) {
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; ++i)
    _Pragma("clang loop unroll(full)") for (uint q = 0; q < 4u; ++q) {
      const uint at = ((part - 1u) * H + dm + i * 16u + cy + (q & 1u) * 8u) * W + dn + (q >> 1u) * 16u + cx;
      thread const auto& f = tile.frag_at(i, q >> 1u);
      const uint o = 4u * (q & 1u);
      *(threadgroup float4*)(park + at) = float4(f[o], f[o + 1u], f[o + 2u], f[o + 3u]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (part == 0u) {
  _Pragma("clang loop unroll(full)") for (uint i = 0; i < FM; ++i)
  _Pragma("clang loop unroll(full)") for (uint q = 0; q < 4u; ++q) {
    const uint r = i * 16u + cy + (q & 1u) * 8u, c = (q >> 1u) * 16u + cx, o = 4u * (q & 1u);
    thread const auto& f = tile.frag_at(i, q >> 1u);
    float4 sum = float4(f[o], f[o + 1u], f[o + 2u], f[o + 3u]);
    if (PARTS > 1) {
      sum = 0.0f + sum;
      _Pragma("clang loop unroll(full)") for (uint p = 0; p + 1u < uint(PARTS); ++p)
        sum += *(const threadgroup float4*)(park + (p * H + dm + r) * W + dn + c);
    }
    *(device vec<T, 4>*)(y + (m0 + r) * uint(N) + n0 + c) = vec<T, 4>(sum);
  }
}
""",
		header: MiMoV26NAXMetalSources.mlxHeader
			+ "\nusing namespace metal;\nusing namespace mlx::steel;\n",
		ensureRowContiguous: true)

	/// One row of K values times N columns, a thread each (PARTS threads, K in as many parts), adding as
	/// `qwen4_prompt_last_row` does: the matrix unit takes 16 inputs a step and adds them in four pairs of pairs.
	private static let lastRowKernel = MLXFast.metalKernel(
		name: "qwen4_prompt_last_row_cores", inputNames: ["x", "w", "scales", "biases"],
		outputNames: ["y"],
		source: """
constexpr uint Q = uint(K / PARTS), Z = uint((ROWS - 1) * 8 / PARTS);
const uint id = thread_position_in_grid.x, lane = thread_index_in_simdgroup;
const uint n = id / uint(PARTS), part = id % uint(PARTS);
const device uint4* wp = (const device uint4*)((const device uchar*)w + n * uint(K) + part * Q);
const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + part * Q);
const device T* sp = scales + n * uint(K / G) + part * (Q / G);
const device T* bp = biases + n * uint(K / G) + part * (Q / G);
float acc = 0.0f;
uint4 next = wp[0];
for (uint g = 0; g < Q / G; ++g) {
  const float s = float(sp[g]), b = float(bp[g]);
  _Pragma("clang loop unroll(full)") for (uint i = 0; i < G / 16; ++i) {
    const uint at = g * (G / 16) + i;
    const uint4 codes = next;
    next = wp[min(at + 1u, Q / 16u - 1u)];
    float4 f[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
      const float4 wv = float4(vec<T, 4>(s * float4(as_type<uchar4>(codes[j])) + b));
      const float4 xv = float4(xp[at * 4u + j]);
      f[j].x = fma(xv.y, wv.y, xv.x * wv.x);
      f[j].y = fma(xv.w, wv.w, xv.z * wv.z);
    }
    acc = acc + (f[0].x + f[2].x);
    acc = acc + (f[0].y + f[2].y);
    acc = acc + (f[1].x + f[3].x);
    acc = acc + (f[1].y + f[3].y);
  }
}
if (PARTS > 1) {
  float sum = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint p = 0; p < uint(PARTS); ++p)
    sum = sum + simd_shuffle(acc, ushort((lane & ~uint(PARTS - 1)) + p));
  acc = sum;
}
// The rows above: a SIMD group clears its share, four values a store.
for (uint i = lane; i < Z; i += 32u) ((device vec<T, 4>*)y)[(id / 32u) * Z + i] = vec<T, 4>(T(0));
if (part == 0u) y[uint(ROWS - 1) * uint(N) + n] = T(acc);
""",
		header: "#include <metal_stdlib>\nusing namespace metal;\n",
		ensureRowContiguous: true, mathMode: .safe)

	/// The sorted ids and the tile descriptors of eight experts with C rows each.
	private static let oneRow = MLXFast.metalKernel(
		name: "qwen4_prompt_last_row_experts", inputNames: ["experts"],
		outputNames: ["ids", "tiles", "tile_count"],
		source: """
const uint i = thread_position_in_grid.x, e = i / uint(C);
const uint id = experts[e];
ids[i] = id;
if (i == e * uint(C)) {
  tiles[4u * e] = i;
  tiles[4u * e + 1u] = id;
  tiles[4u * e + 2u] = uint(C);
  tiles[4u * e + 3u] = 0u;
}
if (i == 0u) tile_count[0] = 8u;
""",
		header: "",
		ensureRowContiguous: true)
}
