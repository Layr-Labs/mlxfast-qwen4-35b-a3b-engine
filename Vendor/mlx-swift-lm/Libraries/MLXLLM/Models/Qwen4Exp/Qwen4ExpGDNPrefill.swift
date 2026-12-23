// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Qwen4 (`qwen4_moe` / `qwen4_exp`, `qwen4L2`) Gated DeltaNet prompt windows.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// The prompt-window chain of a Qwen4 Gated DeltaNet layer, owned by Qwen4
/// and dispatched from `Qwen4ExpDecoderLayer` for one-request prompt chunks
/// (more than the 16 rows of any MTP verification window). It reads the
/// layer's weights from `Qwen35GatedDeltaNet` (the module Qwen4 loads them
/// into) and computes what `Qwen35GatedDeltaNet.cbv2Recurrent` computes for
/// such a window, op for op: the input projections, the causal depthwise
/// conv and SiLU, the L2 q/k norm, the gated delta recurrence (the
/// packed/blocked prompt kernels), the gated output norm and the output
/// projection, with the same output and recurrent states, and it drops the
/// layer's multirow batched states as that path does. Decode steps,
/// verification windows and multirow rows keep `Qwen35GatedDeltaNet`.
/// Kill: DARKBLOOM_QWEN4_GDN_PREFILL_MODULE=0.
enum Qwen4ExpGDNPrefill {
	static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_MODULE"
	/// Wider than any MTP verification window (at most 16 rows).
	static let minimumTokens = 17

	static let enabledByEnvironment: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()
	/// Tests only (nil: the environment's choice).
	@TaskLocal static var enabledOverride: Bool?
	static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

	/// A prompt window's staged recurrent states are computed with their
	/// layer: the layer's output `depends` on them (`tie`). Staged, they stay
	/// lazy until the chunk's transaction evaluates them at its end, and until
	/// then the conv state (`contiguous(qkv[.., S-3..., ..])`) keeps the
	/// layer's whole qkv: 32 MiB a GDN layer for A3B at a 2,048-token chunk,
	/// about 0.94 GiB by the last of its 30 GDN layers (PROVIDER's census:
	/// +0.15 GiB per QSA interval, freed at the next chunk). The same kernels
	/// in another order: the same output and state bits, and no sync. The
	/// PLE layer's staged state is tied the same way
	/// (`Qwen4ExpPLELayer.cbv2Forward(tieState:)`). `qwen4_moe` by default;
	/// an on word extends it to Flash-Next.
	/// Kill: DARKBLOOM_QWEN4_PREFILL_STATE_TIE=0.
	static let stateTieEnvFlag = "DARKBLOOM_QWEN4_PREFILL_STATE_TIE"

	/// An off word: never; an on word: every Qwen4 family; unset: `qwen4_moe`.
	static func stateTieApplies(
		modelType: String?, environment: [String: String] = Qwen4ExpEnvironment.snapshot
	) -> Bool {
		let raw = environment[stateTieEnvFlag]?.trimmingCharacters(in: .whitespacesAndNewlines)
			.lowercased()
		if ["0", "false", "no", "off"].contains(raw ?? "") { return false }
		if ["1", "true", "yes", "on"].contains(raw ?? "") { return true }
		return modelType?.hasPrefix("qwen4_moe") ?? false
	}

	/// `output`, evaluated only with `states` (see `stateTieEnvFlag`): the
	/// same buffer.
	static func tie(_ output: MLXArray, to states: [MLXArray]) -> MLXArray {
		states.isEmpty ? output : depends(input: output, dependencies: states)
	}

	/// Evaluate bit comparisons together. Rounded y alone can hide a state error.
	static func sameBits(_ values: [MLXArray], _ reference: [MLXArray]) throws -> Bool {
		guard !values.isEmpty, values.count == reference.count else { return false }
		var flags = [MLXArray]()
		for (a, b) in zip(values, reference) {
			guard a.shape == b.shape, a.dtype == b.dtype,
				a.dtype == .bfloat16 || a.dtype == .float32
			else { return false }
			let bits: DType = a.dtype == .bfloat16 ? .uint16 : .uint32
			let flag = arrayEqual(a.view(dtype: bits), b.view(dtype: bits))
			guard flag.size == 1, flag.dtype == .bool else { return false }
			flags.append(flag)
		}
		try checkedEval(flags)
		return flags.allSatisfy { $0.item(Bool.self) }
	}

	static func applies(_ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray) -> Bool {
		isEnabled && gdn.qkNormalization == .qwen4L2 && inputs.ndim == 3
			&& inputs.dim(0) == 1 && inputs.dim(1) >= minimumTokens
			&& !(gdn.inProjQKV is HadamardQuantizedLinear)
	}

	struct OutputHalves {
		let first: MLXArray
		let second: MLXArray
	}

	/// `gdn.cbv2Recurrent(inputs, states:)` for a one-request prompt window;
	/// nil where `applies` does not hold. The split-full path can also expose
	/// its two out projections to a consumer that needs only one row at a time.
	static func recurrent(
		_ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
		tieStates: Bool = false, receiveHalves: ((OutputHalves) -> Void)? = nil,
		projected: Qwen35GatedDeltaNet.PairedProjection? = nil
	) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
		guard applies(gdn, inputs), states.count == 1 else { return nil }
		typealias P = Qwen4ExpDecodeProfile
		let S = inputs.dim(1)
		let keep = { (x: MLXArray) in Qwen4ExpActivation.keep(x) }
		if splitOverride ?? (splitRows && splitVerified),
			let split = splitRecurrent(
				gdn, inputs, states: states, tieStates: tieStates,
				receiveHalves: receiveHalves, projected: projected)
		{
			return split
		}

		let (qkv, z, b, a) = P.substage(
			"gdn.proj", { projected ?? gdn.projectInputs(inputs, B: 1, S: S) },
			arrays: { [$0.0, $0.1, $0.2, $0.3] })
		// GDNPromptPlan (918cc1fa-7de2-4204-9525-f7de9d1df4ed): shared zeros on cold windows.
		let coldStates = Qwen4ExpGDNPromptPlan.coldStates(for: gdn, dtype: inputs.dtype)
		let convState =
			states[0]?.conv
			?? coldStates?.conv
			?? MLXArray.zeros([1, gdn.convKernelSize - 1, gdn.convDim], dtype: inputs.dtype)
		let ssmState =
			states[0]?.ssm
			?? coldStates?.ssm
			?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)

		let nKeep = gdn.convKernelSize - 1
		let q: MLXArray
		let k: MLXArray
		let v: MLXArray
		let newConvState: MLXArray
		if let prework = P.substage(
			"gdn.qk",
			{
				Qwen4ExpGDNPrefillPrework.applyWithConvState(
					convState: convState, qkv: qkv, weight: gdn.conv1d.weight,
					bias: gdn.conv1d.bias, keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads,
					keyDim: gdn.headKDim, valueDim: gdn.headVDim)
			},
			arrays: { p in
				guard let p else { return [] }
				return p.convState.map { [p.q, p.k, p.v, $0] } ?? [p.q, p.k, p.v]
			})
		{
			(q, k, v) = (prework.q, prework.k, prework.v)
			// The last K-1 rows of [conv state; window]: the window's own.
			newConvState = prework.convState ?? contiguous(qkv[0..., (S - nKeep)..., 0...])
		} else {
			// Causal depthwise conv over [conv state; window], then SiLU.
			let convInput = concatenated([keep(convState), keep(qkv)], axis: 1)
			newConvState = keep(convInput[0..., (convInput.dim(1) - nKeep)...])
			let conv = gdn.conv1d(convInput)
			let convOut = keep(
				Qwen4ExpFusions.isEnabled ? Qwen4ExpFusions.silu(conv) : silu(conv))
			let convSplit = MLX.split(convOut, indices: [gdn.keyDim, 2 * gdn.keyDim], axis: -1)
			v = keep(convSplit[2].reshaped(1, S, gdn.numVHeads, gdn.headVDim))
			(q, k) = P.substage(
				"gdn.qk",
				{
					l2QK(
						q: convSplit[0].reshaped(1, S, gdn.numKHeads, gdn.headKDim),
						k: convSplit[1].reshaped(1, S, gdn.numKHeads, gdn.headKDim),
						headDim: gdn.headKDim)
				}, arrays: { [$0.0, $0.1, v] })
		}

		let (out, newSsmState) = P.substage(
			"gdn.recur",
			{
				PromptDelta(q: q, k: k, v: v, a: a, b: b, state: ssmState).update(gdn)
			}, arrays: { [$0.0, $0.1] })
		// As the shared prompt path: a one-request window drops the last
		// multirow step's batched states (they would stay resident).
		gdn.qwen4ClearRowBatch()

		let normedOut = P.substage("gdn.norm") { () -> MLXArray in
			if case .sigmoid = gdn.norm.gateActivation,
				let fused = Qwen4ExpGDNGatedNorm.applyPrompt(
					out: out, gate: z, weight: gdn.norm.weight, eps: gdn.norm.eps)
			{
				return fused
			}
			return gdn.gatedOutputNorm(out, gate: z)
		}
		let output = P.substage("gdn.out_proj") {
			Qwen4ExpAffineQMM.apply(gdn.outProj, normedOut.reshaped(1, S, -1))
		}
		return (
			tieStates ? tie(output, to: [newConvState, newSsmState]) : output,
			[CBv2RecurrentLayerState(conv: newConvState, ssm: newSsmState)]
		)
	}

	/// SPLIT_ROWS: rows 0 ..< S/2 (A) and S/2 ..< S (B) of one prompt window.
	/// in(A); prework(A); rec(A) with in(B) encoded right after it (no buffer
	/// shared, so MLX puts them in one barrier epoch); prework(B) with A's last
	/// three qkv rows as its conv history; rec(B) from A's state; the gated norm
	/// per half (row-wise), one concatenation, the whole-window out-projection.
	/// Same arithmetic per row and per step, checked at load
	/// (`preCheckSplit`). `DARKBLOOM_QWEN4_GDN_SPLIT_ROWS` -> `splitRows`, read
	/// per window.
	nonisolated(unsafe) static var splitRows: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SPLIT_ROWS"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()
	nonisolated(unsafe) static var splitVerified = false
	@TaskLocal static var splitOverride: Bool?
	/// Full form: out(A) on `Qwen4ExpGDNHalfOut` beside rec(B), norm(A) beside
	/// prework(B). `DARKBLOOM_QWEN4_GDN_SPLIT_FULL` -> `splitFull`, read per
	/// window; needs `Qwen4ExpGDNHalfOut.verified`.
	nonisolated(unsafe) static var splitFull: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SPLIT_FULL"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()
	@TaskLocal static var splitFullOverride: Bool?

	private enum Schedule: String { case standard, separate, delayed }
	nonisolated(unsafe) private static var schedule = Schedule.standard

	private static func splitRecurrent(
		_ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, states: [CBv2RecurrentLayerState?],
		tieStates: Bool, trial: Schedule? = nil, receiveHalves: ((OutputHalves) -> Void)? = nil,
		projected: Qwen35GatedDeltaNet.PairedProjection? = nil
	) -> (output: MLXArray, states: [CBv2RecurrentLayerState])? {
		let S = inputs.dim(1)
		let h = S / 2
		let nKeep = gdn.convKernelSize - 1
		guard S >= 256, S % 8 == 0, h >= Qwen4ExpGDNPrefillSeq.minT, h > nKeep else { return nil }
		let coldStates = Qwen4ExpGDNPromptPlan.coldStates(for: gdn, dtype: inputs.dtype)
		let convState =
			states[0]?.conv
			?? coldStates?.conv
			?? MLXArray.zeros([1, nKeep, gdn.convDim], dtype: inputs.dtype)
		let ssmState =
			states[0]?.ssm
			?? coldStates?.ssm
			?? MLXArray.zeros([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], dtype: .float32)
		func prework(_ conv: MLXArray, _ qkv: MLXArray)
			-> (q: MLXArray, k: MLXArray, v: MLXArray, convState: MLXArray?)?
		{
			Qwen4ExpGDNPrefillPrework.applyWithConvState(
				convState: conv, qkv: qkv, weight: gdn.conv1d.weight, bias: gdn.conv1d.bias,
				keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, keyDim: gdn.headKDim,
				valueDim: gdn.headVDim)
		}
		func recur(_ p: (q: MLXArray, k: MLXArray, v: MLXArray), a: MLXArray, b: MLXArray,
			state: MLXArray, besideInput: Bool = false
		) -> (MLXArray, MLXArray)? {
			PromptDelta(q: p.q, k: p.k, v: p.v, a: a, b: b, state: state)
				.update(gdn, besideInput: besideInput)
		}
		// The whole-window path's own choice, per half (row-wise).
		func norm(_ out: MLXArray, _ z: MLXArray) -> MLXArray? {
			if case .sigmoid = gdn.norm.gateActivation,
				let fused = Qwen4ExpGDNGatedNorm.applyPrompt(
					out: out, gate: z, weight: gdn.norm.weight, eps: gdn.norm.eps)
			{
				return fused
			}
			return gdn.gatedOutputNorm(out, gate: z)
		}
		let fullForm =
			(splitFullOverride ?? (splitFull && Qwen4ExpGDNHalfOut.verified))
			&& Qwen4ExpGDNHalfOut.supports(gdn.outProj) != nil
		// The gate z is read by the norm alone, so the second half's z runs beside its recurrence, which leaves the matrix units free
		// (-0.24 ms a prompt; beside the short prework launches it costs up to 1.3 ms). A barrier waits for every launch before it:
		// [in A] [prework A] [rec A, qkv + gates B] [prework B, norm A] [rec B, out A, z B] [norm B] [out B]. `after` fixes the order only.
		let selected: Schedule = trial ?? schedule
		// The connected trial runs before preCheckPrompt. It compares against the
		// unfused norm. Serving additionally requires the standalone norm check.
		if selected == .delayed, projected == nil, fullForm, S == 512,
			trial == .delayed || Qwen4ExpGDNGatedNorm.delayedZVerified,
			inputs.dtype == .bfloat16, inputs.shape == [1, 512, 2048],
			case .sigmoid = gdn.norm.gateActivation,
			let plan = Qwen4ExpPrefillDense.delayedZ(gdn), let half = Qwen4ExpGDNHalfOut.supports(gdn.outProj)
		{
			let a = plan.project(inputs, 0), first = Qwen4ExpPrefillDense.delayedWidths[0] - 64
			let qa = a[0..., 0..., ..<8192]
			guard let preA = prework(convState, qa),
				let recA = recur((preA.q, preA.k, preA.v), a: a[0..., 0..., (first + 32)...],
					b: a[0..., 0..., first ..< first + 32], state: ssmState, besideInput: true)
			else { return nil }
			let b = plan.project(depends(input: inputs, dependencies: [recA.0]), 1), gates = Qwen4ExpPrefillDense.delayedWidths[1] - 64
			let qb = b[0..., 0..., ..<8192]
			let convB = preA.convState ?? contiguous(qa[0..., (h - nKeep)..., 0...])
			guard let preB = prework(convB, qb),
				let normA = Qwen4ExpGDNGatedNorm.delayedZ(
					out: depends(input: recA.0, dependencies: [preB.q]), early: a, late: b, first: true,
					weight: gdn.norm.weight, eps: gdn.norm.eps),
				let recB = recur((depends(input: preB.q, dependencies: [normA]), preB.k, preB.v),
					a: b[0..., 0..., (gates + 32)...], b: b[0..., 0..., gates..<gates + 32], state: recA.1)
			else { return nil }
			let outA = Qwen4ExpGDNHalfOut.launch(
				depends(input: normA.reshaped([h, -1]), dependencies: [recB.0]), half, besideRecurrence: true)
			let c = plan.project(depends(input: inputs, dependencies: [outA]), 2)
			guard let normB = Qwen4ExpGDNGatedNorm.delayedZ(
				out: depends(input: recB.0, dependencies: [outA, c]), early: b, late: c, first: false,
				weight: gdn.norm.weight, eps: gdn.norm.eps)
			else { return nil }
			let outB = Qwen4ExpGDNHalfOut.launch(normB.reshaped([h, -1]), half, secondHalf: true)
			let y = concatenated([outA, outB], axis: 0).reshaped(1, S, -1)
			gdn.qwen4ClearRowBatch()
			let conv = preB.convState ?? contiguous(qb[0..., (h - nKeep)..., 0...])
			if let receiveHalves {
				let data = outB.reshaped(1, h, -1)
				let last = tieStates ? tie(data, to: [conv, recB.1]) : data
				receiveHalves(OutputHalves(first: outA.reshaped(1, h, -1), second: last))
			}
			return (tieStates ? tie(y, to: [conv, recB.1]) : y,
				[CBv2RecurrentLayerState(conv: conv, ssm: recB.1)])
		}
		if projected == nil, fullForm, selected == .separate, S == 512, inputs.dtype == .bfloat16,
			inputs.shape == [1, 512, 2048], let plan = Qwen4ExpPrefillDense.splitInput(gdn),
			let half = Qwen4ExpGDNHalfOut.supports(gdn.outProj)
		{
			func after(_ v: MLXArray, _ last: MLXArray) -> MLXArray { depends(input: v, dependencies: [last]) }
			let x: MLXArray = inputs.reshaped(512, 2048)
			let xB: MLXArray = x[256...]
			// stages 1 and 2
			let halfA: MLXArray = inputs[0..., ..<h, 0...]
			let inA: Qwen35GatedDeltaNet.PairedProjection = gdn.projectInputs(halfA, B: 1, S: h)
			guard let preA = prework(convState, inA.qkv) else { return nil }
			// stage 3
			guard let recA = recur((preA.q, preA.k, preA.v), a: inA.a, b: inA.b, state: ssmState) else { return nil }
			let inB: MLXArray = plan.qkvGates(after(xB, recA.0))
			let qkvB: MLXArray = inB[0..., 0..., ..<8192]
			let bB: MLXArray = inB[0..., 0..., 8192..<8224]
			let aB: MLXArray = inB[0..., 0..., 8224...]
			// stage 4
			let tailA: MLXArray = preA.convState ?? contiguous(inA.qkv[0..., (h - nKeep)..., 0...])
			guard let preB = prework(tailA, qkvB) else { return nil }
			guard let normA = norm(after(recA.0, preB.q), inA.z) else { return nil }
			// stage 5
			let qB: MLXArray = after(preB.q, normA)
			guard let recB = recur((qB, preB.k, preB.v), a: aB, b: bB, state: recA.1) else { return nil }
			let flatA: MLXArray = normA.reshaped([h, -1])
			let outA: MLXArray = Qwen4ExpGDNHalfOut.launch(after(flatA, recB.0), half)
			let zB: MLXArray = plan.z(after(xB, outA))
			// stages 6 and 7
			guard let normB = norm(after(recB.0, zB), zB) else { return nil }
			let flatB: MLXArray = normB.reshaped([h, -1])
			let outB: MLXArray = Qwen4ExpGDNHalfOut.launch(flatB, half, secondHalf: true)
			let y: MLXArray = concatenated([outA, outB], axis: 0).reshaped(1, S, -1)
			gdn.qwen4ClearRowBatch()
			let conv: MLXArray = preB.convState ?? contiguous(qkvB[0..., (h - nKeep)..., 0...])
			let ssm: MLXArray = recB.1
			if let receiveHalves {
				let first: MLXArray = outA.reshaped(1, h, -1)
				let data: MLXArray = outB.reshaped(1, h, -1)
				let second: MLXArray = tieStates ? tie(data, to: [conv, ssm]) : data
				receiveHalves(OutputHalves(first: first, second: second))
			}
			let output: MLXArray = tieStates ? tie(y, to: [conv, ssm]) : y
			return (output, [CBv2RecurrentLayerState(conv: conv, ssm: ssm)])
		}
		func rows(_ range: Range<Int>) -> Qwen35GatedDeltaNet.PairedProjection? {
			guard let p = projected else { return nil }
			return (p.qkv[0..., range, 0...], p.z[0..., range, 0..., 0...],
				p.b[0..., range, 0...], p.a[0..., range, 0...])
		}
		let a0 = rows(0 ..< h) ?? gdn.projectInputs(inputs[0..., ..<h, 0...], B: 1, S: h)
		guard let preA = prework(convState, a0.qkv),
			let recA = recur((preA.q, preA.k, preA.v), a: a0.a, b: a0.b, state: ssmState,
				besideInput: projected == nil && S == 512)
		else { return nil }
		// Encode in(B) after rec(A): an order-only dependency, no shared buffer.
		// Full form: A's gate rows are made contiguous here (the copy the gated
		// norm makes anyway), so norm(A) needs no barrier of its own later.
		// With the strided-gate norm (dadon's 2df37386) there is no copy to place.
		let zCopy = fullForm && !Qwen4ExpGDNGatedNorm.promptZStridedEnabled
		let zA = zCopy ? contiguous(a0.z) : a0.z
		let b0 = rows(h ..< S) ?? gdn.projectInputs(
			depends(
				input: inputs[0..., h..., 0...], dependencies: zCopy ? [recA.0, zA] : [recA.0]),
			B: 1, S: h)
		let convB =
			Qwen4ExpGDNPrefillPrework.reuseConvEnabled
			? (preA.convState ?? contiguous(a0.qkv[0..., (h - nKeep)..., 0...]))
			: contiguous(a0.qkv[0..., (h - nKeep)..., 0...])
		guard let preB = prework(convB, b0.qkv)
		else { return nil }
		let output: MLXArray
		var outputHalves: OutputHalves?
		let recB: (MLXArray, MLXArray)
		if fullForm, let half = Qwen4ExpGDNHalfOut.supports(gdn.outProj) {
			// [prework(B), norm(A)] then [rec(B), out(A)]: order-only dependencies.
			guard let normA = norm(depends(input: recA.0, dependencies: [preB.q]), zA),
				let rB = recur(
					(depends(input: preB.q, dependencies: [normA]), preB.k, preB.v), a: b0.a,
					b: b0.b, state: recA.1),
				case let outA = Qwen4ExpGDNHalfOut.launch(
					depends(input: normA.reshaped([h, -1]), dependencies: [rB.0]), half,
					besideRecurrence: S == 512),
				let normB = norm(depends(input: rB.0, dependencies: [outA]), b0.z)
			else { return nil }
			recB = rB
			let outB = Qwen4ExpGDNHalfOut.launch(normB.reshaped([h, -1]), half, secondHalf: true)
			if receiveHalves != nil {
				outputHalves = OutputHalves(
					first: outA.reshaped(1, h, -1), second: outB.reshaped(1, h, -1))
			}
			output = concatenated([outA, outB], axis: 0).reshaped(1, S, -1)
		} else {
			guard let rB = recur((preB.q, preB.k, preB.v), a: b0.a, b: b0.b, state: recA.1),
				let normA = norm(recA.0, a0.z), let normB = norm(rB.0, b0.z)
			else { return nil }
			recB = rB
			let normed = concatenated([normA, normB], axis: 1)
			output = Qwen4ExpAffineQMM.apply(gdn.outProj, normed.reshaped(1, S, -1))
		}
		gdn.qwen4ClearRowBatch()
		let newConvState = preB.convState ?? contiguous(b0.qkv[0..., (h - nKeep)..., 0...])
		let newSsmState = recB.1
		if let receiveHalves, let outputHalves {
			// The consumer reads both halves together, so one state tie suffices.
			let second = tieStates
				? tie(outputHalves.second, to: [newConvState, newSsmState]) : outputHalves.second
			receiveHalves(OutputHalves(first: outputHalves.first, second: second))
		}
		return (
			tieStates ? tie(output, to: [newConvState, newSsmState]) : output,
			[CBv2RecurrentLayerState(conv: newConvState, ssm: newSsmState)]
		)
	}

	/// Load check of SPLIT_ROWS on the first GDN layer: output and both
	/// states, split against whole, bit for bit, cold and warm states.
	static func preCheckSplit(_ gdn: Qwen35GatedDeltaNet?) {
		guard let gdn else { return }
		schedule = .standard
		PromptDelta.reset()
		let start = DispatchTime.now().uptimeNanoseconds
		Qwen4ExpGDNHalfOut.preCheck(gdn.outProj)
		var lines = [String]()
		let ok = (try? withError { error -> Bool in
			for (i, warm) in [false, true].enumerated() {
				let x = (MLXRandom.normal([1, 512, gdn.hiddenSize], key: MLXRandom.key(UInt64(6100 + i))) * 0.5)
					.asType(.bfloat16)
				var states: [CBv2RecurrentLayerState?] = [nil]
				if warm {
					let conv = (MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim], key: MLXRandom.key(6200)) * 0.5).asType(.bfloat16)
					let ssm = MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], key: MLXRandom.key(6201)) * 0.1
					states = [CBv2RecurrentLayerState(conv: conv, ssm: ssm)]
				}
				guard let whole = $splitOverride.withValue(false, operation: { recurrent(gdn, x, states: states) }),
					let wc = whole.states.first?.conv, let ws = whole.states.first?.ssm
				else { lines.append("warm=\(warm): unavailable"); return false }
				// In-only form, and the full form where its out kernel passed.
				for full in Qwen4ExpGDNHalfOut.verified ? [false, true] : [false] {
					guard
						let split = $splitFullOverride.withValue(full, operation: {
							splitRecurrent(gdn, x, states: states, tieStates: false)
						}),
						let sc = split.states.first?.conv, let ss = split.states.first?.ssm
					else { lines.append("warm=\(warm) full=\(full): unavailable"); return false }
					try error.check()
					let same = try sameBits([split.output, sc, ss], [whole.output, wc, ws])
					lines.append("warm=\(warm) full=\(full): " + (same ? "same" : "DIFFERENT"))
					if !same {
						if full { Qwen4ExpGDNHalfOut.verified = false; continue }
						return false
					}
				}
			}
			return true
		}) ?? false
		splitVerified = ok
		let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
		FileHandle.standardError.write(
			Data(("[qwen4-gdn-split-rows] load-time check against the whole window: "
				+ (ok ? "ok" : "failed, off") + "; " + lines.joined(separator: "; ")
				+ "; full form \(Qwen4ExpGDNHalfOut.verified ? "on" : "off")"
				+ String(format: "; %.0f ms", ms)
				+ "; switches \(splitRows ? "on" : "off")/\(splitFull ? "on" : "off")\n").utf8))
		if ok {
			PromptDelta.prepare(gdn)
			if splitFull && splitRows && Qwen4ExpGDNHalfOut.verified,
				Qwen4ExpPrefillDense.splitInput(gdn) != nil
			{
				selectSchedule(gdn)
			}
			if splitRows {
				let run = splitTrial(gdn)
				PromptDelta.checkHalves { run(Qwen4ExpPrefillDense.delayZ ? .standard : schedule, $0) }
				if Qwen4ExpPrefillDense.delayZ, splitFull, Qwen4ExpGDNHalfOut.verified,
					Qwen4ExpPrefillDense.delayedZ(gdn) != nil, case .sigmoid = gdn.norm.gateActivation
				{
					// Compare complete windows including both states and the selected recurrence.
					let passed = try? withError { fault -> Bool in
						for i in 0..<3 {
							let ref = run(.standard, i), got = run(.delayed, i)
							guard try sameBits(got, ref) else { return false }
							try fault.check()
						}
						return true
					}
					if passed == true { schedule = .delayed }
					FileHandle.standardError.write(Data("[qwen4-gdn-delay-z] windows \(passed == true ? "same, on" : "failed, off")\n".utf8))
				}
			}
		}
	}

	/// A split window of one of three inputs, the second with a warm state: output and both states.
	private static func splitTrial(_ gdn: Qwen35GatedDeltaNet) -> (Schedule, Int) -> [MLXArray] {
		let sizes: [Float] = [0.25, 1.5, 0.25]
		var xs = [MLXArray]()
		for (i, size) in sizes.enumerated() {
			let key: MLXArray = MLXRandom.key(UInt64(9650 + i))
			let x: MLXArray = MLXRandom.normal([1, 512, 2048], key: key) * size
			xs.append(x.asType(.bfloat16))
		}
		let convShape: [Int] = [1, gdn.convKernelSize - 1, 8192]
		let convNoise: MLXArray = MLXRandom.normal(convShape, key: MLXRandom.key(9654)) * Float(0.5)
		let conv: MLXArray = convNoise.asType(.bfloat16)
		let ssm = MLXRandom.normal([1, 32, 128, 128], key: MLXRandom.key(9655)) * 0.1
		let warm = CBv2RecurrentLayerState(conv: conv, ssm: ssm)
		let inputs: [MLXArray] = xs
		return { s, i in
			guard let r = splitRecurrent(gdn, inputs[i], states: [i == 1 ? warm : nil], tieStates: false, trial: s),
				let c = r.states.first?.conv, let h = r.states.first?.ssm else { return [] }
			return [r.output, c, h]
		}
	}

	/// The delayed z (`separate`) is served once the connected path gives the same bits, cold and with a state. No race: the order between
	/// launches was measured in whole prompts, a load's few trials cannot resolve it.
	private static func selectSchedule(_ gdn: Qwen35GatedDeltaNet) {
		let run: (Schedule, Int) -> [MLXArray] = splitTrial(gdn)
		let checked: Bool? = try? withError { fault -> Bool in
			for i in 0 ..< 3 {
				let new: [MLXArray] = run(.separate, i)
				let old: [MLXArray] = run(.standard, i)
				guard try sameBits(new, old) else { return false }
				try fault.check()
			}
			return true
		}
		let same: Bool = checked ?? false
		if same { schedule = .separate }
		let verdict: String = same ? "served" : "check failed, whole product kept"
		let line: String = "[qwen4-gdn-phases] z beside the recurrence: " + verdict + "\n"
		FileHandle.standardError.write(Data(line.utf8))
	}

	/// The `qwen4L2` q/k normalization of `Qwen35GatedDeltaNet.normalizedQK`.
	private static func l2QK(q: MLXArray, k: MLXArray, headDim: Int) -> (MLXArray, MLXArray) {
		let dtype = q.dtype
		let scale = MLXArray(pow(Float(headDim), -0.5)).asType(dtype)
		if Qwen4ExpFusions.isEnabled {
			let (qNormed, kNormed) = Qwen4ExpFusions.l2QK(q: q, k: k, scale: scale)
			return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
		}
		let qNormed = q * rsqrt(q.square().sum(axis: -1, keepDims: true) + 1e-6) * scale
		let kNormed = k * rsqrt(k.square().sum(axis: -1, keepDims: true) + 1e-6)
		return (Qwen4ExpActivation.keep(qNormed), Qwen4ExpActivation.keep(kNormed))
	}
}

/// The prompt-window prework of a Qwen4 GDN layer in one launch: the causal
/// depthwise conv over [conv state; window], SiLU, the L2 norm of every q and
/// k head and the q scale, writing contiguous q, k and v. One simdgroup per
/// (row, 128-channel head), four channels a lane. Each channel's conv is the
/// unfused ops' arithmetic (`GatedDeltaConvolution`: the four taps
/// accumulated in fp32 in order, rounded once, then SiLU with MLX's precise
/// `Sigmoid` at the activation dtype); each head's norm is MLX's per-row
/// reduction order (`Qwen4ExpGDNL2QK`: the squares at the activation dtype,
/// four consecutive values a lane added in order, `simd_sum` widened to fp32
/// and rounded once, then the compiled elementwise tail). Both are the
/// launches the decode path already folds and the earlier prefill fold
/// proved bit-identical at prompt widths, here in one launch with no conv
/// input or conv output materialized. Kill: DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK=0.
enum Qwen4ExpGDNPrefillPrework {
	static let envFlag = "DARKBLOOM_QWEN4_GDN_PREFILL_PREWORK"
	static let enabledByEnvironment: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()
	/// Tests only (nil: the environment's choice).
	@TaskLocal static var enabledOverride: Bool?
	static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

	/// Emit `newConvState` `[1, 3, C]` in the same prework launch, eliminating
	/// 30 separate copy kernels per prefill. Kill: `DARKBLOOM_QWEN4_GDN_PREFILL_CS=0`.
	static let fuseConvStateEnabled: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_CS"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()

	private struct LaunchKey: Hashable {
		let steps: Int
		let keyHeads: Int
		let valueHeads: Int
		let channels: Int
		let sliding: Bool
		let stream: Bool
		let near: Bool
	}
	private static let launchLock = NSLock()
	nonisolated(unsafe) private static var launchCache:
		[LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
	nonisolated(unsafe) private static var scale128Cached: MLXArray?

	private static func scale128() -> MLXArray {
		launchLock.withLock {
			if let s = scale128Cached { return s }
			let s = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
			eval(s)
			scale128Cached = s
			return s
		}
	}

	/// Reuse `preA.convState` instead of slicing/copying `a0.qkv`.
	/// Kill: `DARKBLOOM_QWEN4_GDN_REUSE_CONV=0`.
	static let reuseConvEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_REUSE_CONV")

	/// `(q, k, v, convState?)` `[1, S, H, 128]` + optional `[1, 3, C]`.
	static func applyWithConvState(
		convState: MLXArray, qkv: MLXArray, weight: MLXArray, bias: MLXArray?,
		keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
	) -> (q: MLXArray, k: MLXArray, v: MLXArray, convState: MLXArray?)? {
		if fuseConvStateEnabled, qkv.ndim == 3, qkv.dim(1) >= 3 {
			let channels = 2 * keyHeads * keyDim + valueHeads * valueDim
			guard isEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
				GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
				ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
				bias == nil, keyDim == 128, valueDim == 128,
				qkv.dim(0) == 1, qkv.dim(2) == channels, qkv.dtype == .bfloat16,
				convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
				convState.dim(2) == channels, convState.dtype == .bfloat16,
				weight.ndim == 3, weight.dim(0) == channels, weight.dim(1) == 4,
				weight.dim(2) == 1, weight.dtype == .bfloat16
			else { return nil }
			let outputs = csOutputs(
				[convState, qkv, weight, scale128()], keyHeads: keyHeads, valueHeads: valueHeads)
			guard outputs.count == 4 else { return nil }
			return (outputs[0], outputs[1], outputs[2], outputs[3])
		}
		guard let base = apply(
			convState: convState, qkv: qkv, weight: weight, bias: bias,
			keyHeads: keyHeads, valueHeads: valueHeads, keyDim: keyDim, valueDim: valueDim)
		else { return nil }
		return (base.q, base.k, base.v, nil)
	}

	/// DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE=0 keeps one output row per SIMD group.
	private static let slideEnabled: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()
	nonisolated(unsafe) private static var useSliding = false
	/// Streaming 4-row sliding prework (`55 GPR <= 64, 0 B spill, 0 B TGP, -39% text`
	/// vs `slide4_vec`'s `108 GPR`). Env: `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_STREAM=0|race|force`.
	private static let slideStreamMode: String = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_STREAM"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
		if ["0", "false", "off", "no"].contains(raw) { return "off" }
		return raw == "force" ? "force" : "race"
	}()
	nonisolated(unsafe) private static var useSlidingStream = false

	/// Check all four outputs, including raw conv history, on strided fused
	/// projection views. The timing samples use distinct, evaluated inputs.
	static func prepareSliding(_ gdn: Qwen35GatedDeltaNet) {
		guard slideEnabled, isEnabled, fuseConvStateEnabled, Qwen4ExpGDNPrefill.isEnabled,
			Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
			GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
			ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
			gdn.numKHeads == 16, gdn.numVHeads == 32, gdn.headKDim == 128, gdn.headVDim == 128,
			gdn.conv1d.bias == nil, gdn.conv1d.weight.shape == [8192, 4, 1],
			gdn.conv1d.weight.dtype == .bfloat16
		else { return }
		let passed = (try? withError { error -> Bool in
			CBv2DeferredHostFill.resolveBeforeEvaluation()
			let scale = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
			var inputs = [[MLXArray]]()
			for (i, t) in [512, 512, 512, 68].enumerated() {
				let key = MLXRandom.split(key: MLXRandom.key(UInt64(9320 + i)), into: 2)
				let fused = MLXRandom.normal([1, t, 12_352], key: key[0]).asType(.bfloat16)
				let st = i == 0 ? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
					: MLXRandom.normal([1, 3, 8192], key: key[1]).asType(.bfloat16)
				let args = [st, fused[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale]
				try error.check()
				try checkedEval(args)
				let ref = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: false)
				let got = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: true)
				try error.check()
				guard ref.count == 4, try Qwen4ExpGDNPrefill.sameBits(got, ref) else {
					return false
				}
				if t == 512 { inputs.append(args) }
			}
			try error.check()
			let faster = try Qwen4ExpKernelChoice.preferAlternative(
				"GDN sliding prework", outputs: 4
			) { sliding, i in
				let result = csOutputs(inputs[i], keyHeads: 16, valueHeads: 32, probe: sliding)
				try error.check()
				return result
			}
			try error.check()
			return faster
		}) ?? false
		launchLock.withLock { useSliding = passed }
		guard slideStreamMode != "off" else { return }
		let t0 = DispatchTime.now().uptimeNanoseconds
		var ratioNote = ""
		var near: Bool = slidingNearKernel != nil
		let streamWon = (try? withError { error -> Bool in
			CBv2DeferredHostFill.resolveBeforeEvaluation()
			let scale = MLXArray(pow(Float(128), -0.5)).asType(.bfloat16).reshaped([1])
			for (i, t) in [512, 512, 512, 68].enumerated() {
				let key = MLXRandom.split(key: MLXRandom.key(UInt64(9420 + i)), into: 2)
				let fused = MLXRandom.normal([1, t, 12_352], key: key[0]).asType(.bfloat16)
				let st = i == 0 ? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
					: MLXRandom.normal([1, 3, 8192], key: key[1]).asType(.bfloat16)
				let args = [st, fused[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale]
				try error.check(); try checkedEval(args)
				let ref = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: false, streamProbe: false)
				let got = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: true, streamProbe: true)
				try error.check()
				guard ref.count == 4, try Qwen4ExpGDNPrefill.sameBits(got, ref) else {
					ratioNote = "DIFF"; return false
				}
				guard near else { continue }
				let other: [MLXArray] = csOutputs(args, keyHeads: 16, valueHeads: 32, probe: true, streamProbe: true, nearProbe: true)
				try error.check()
				near = try Qwen4ExpGDNPrefill.sameBits(other, ref)
			}
			if slideStreamMode == "force" { ratioNote = "forced"; return true }
			// 8 distinct fused [1, 512, 12352] buffers (~96 MiB >> 48 MB SLC, cutoff=0.985)
			let count = 8
			var raceArgs = [[MLXArray]]()
			for i in 0 ..< count {
				let key = MLXRandom.split(key: MLXRandom.key(UInt64(9500 + i)), into: 2)
				let fused = MLXRandom.normal([1, 512, 12_352], key: key[0]).asType(.bfloat16)
				let st = MLXRandom.normal([1, 3, 8192], key: key[1]).asType(.bfloat16)
				raceArgs.append([st, fused[0..., 0..., 0 ..< 8192], gdn.conv1d.weight, scale])
			}
			eval(raceArgs.flatMap { $0 }); try error.check()
			func bench(_ alt: Bool) -> Double {
				var best = Double.greatestFiniteMagnitude
				for r in 0 ..< 3 {
					let s0 = DispatchTime.now().uptimeNanoseconds
					var outs = [MLXArray]()
					for a in raceArgs {
						outs += csOutputs(
							a, keyHeads: 16, valueHeads: 32,
							probe: alt ? true : passed, streamProbe: alt)
					}
					eval(outs)
					let dt = Double(DispatchTime.now().uptimeNanoseconds - s0)
					if r > 0 && dt < best { best = dt }
				}
				return best
			}
			let baseNs = bench(false), altNs = bench(true), ratio = altNs / baseNs
			ratioNote = String(format: "ratio=%.4f", ratio)
			return ratio < 0.985
		}) ?? false
		launchLock.withLock {
			useSlidingStream = streamWon
			useNear = streamWon && near
			if streamWon { useSliding = true }
		}
		let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
		FileHandle.standardError.write(
			Data(String(format: "[qwen4-gdn-slide-stream] %@ (%@), %@, %.0f ms\n", streamWon ? "selected" : "kept", ratioNote, useNear ? "near rows bit-exact, used" : "near rows off", ms).utf8))
	}

	private static func csOutputs(
		_ args: [MLXArray], keyHeads: Int, valueHeads: Int,
		probe: Bool? = nil, streamProbe: Bool? = nil, nearProbe: Bool? = nil
	) -> [MLXArray] {
		let steps = args[1].dim(1)
		let channels = args[1].dim(2)
		let eligible = keyHeads == 16 && valueHeads == 32 && steps >= 64 && steps.isMultiple(of: 4)
		guard probe != true || eligible else { return [] }
		let (launch, sliding, _) = launchLock.withLock {
			() -> (MLXFast.MLXFastKernel.Launch, Bool, Bool) in
			let sliding = eligible && (probe ?? useSliding)
			let stream = sliding && (streamProbe ?? useSlidingStream)
			let near: Bool = stream && slidingNearKernel != nil && (nearProbe ?? useNear)
			let key = LaunchKey(
				steps: steps, keyHeads: keyHeads, valueHeads: valueHeads, channels: channels,
				sliding: sliding, stream: stream, near: near)
			if let cached = launchCache[key] { return (cached, sliding, stream) }
			let streamed: MLXFast.MLXFastKernel = near ? slidingNearKernel ?? slidingStreamKernel : slidingStreamKernel
			let kObj = stream ? streamed : (sliding ? slidingKernel : csKernel)
			let built = kObj.prepare(
				template: [("T", DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads)],
				grid: (32, sliding ? steps / 4 : steps, 2 * keyHeads + valueHeads),
				threadGroup: (32, 1, 1),
				outputShapes: [
					[1, steps, keyHeads, 128], [1, steps, keyHeads, 128],
					[1, steps, valueHeads, 128], [1, 3, channels],
				],
				outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
			if launchCache.count < 64 { launchCache[key] = built }
			return (built, sliding, stream)
		}
		let outputs = launch(args)
		guard outputs.count == 4, outputs.allSatisfy({ $0.dtype == .bfloat16 }),
			outputs[0].shape == [1, steps, keyHeads, 128], outputs[1].shape == outputs[0].shape,
			outputs[2].shape == [1, steps, valueHeads, 128], outputs[3].shape == [1, 3, channels]
		else {
			guard probe == nil, sliding else { return [] }
			return csOutputs(args, keyHeads: keyHeads, valueHeads: valueHeads, probe: false, streamProbe: false)
		}
		return outputs
	}

	private static let csKernel = MLXFast.metalKernel(
		name: "darkbloom_qwen4_gdn_prefill_prework_cs",
		inputNames: ["st", "xin", "w", "qs"],
		outputNames: ["qn", "kn", "vn", "cs"],
		source: """
constexpr int D = 128;
constexpr int KEPT = 3;
const uint lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.z;
const uint S = uint(xin_shape[1]);
const uint C = uint(2 * HK + HV) * D;
if (t >= S || head >= uint(2 * HK + HV)) { return; }
const uint c0 = head * D + lane * 4;
const bool write_cs = (t + KEPT >= S);
const size_t cs_row = write_cs ? size_t(t + KEPT - S) : 0;
T x[4];
for (int i = 0; i < 4; i++) {
    const uint c = c0 + uint(i);
    float acc = 0.0;
    for (int j = 0; j < KEPT + 1; ++j) {
        const int r = int(t) + j;
        const T value = r < KEPT
            ? st[r * st_strides[1] + c * st_strides[2]]
            : xin[(r - KEPT) * xin_strides[1] + c * xin_strides[2]];
        if (write_cs && j == KEPT) {
            cs[cs_row * C + c] = value;
        }
        acc += static_cast<float>(value) * w[c * w_strides[0] + j * w_strides[1]];
    }
    const T conv = static_cast<T>(acc);
    const T sig = Qwen4PreworkSigmoid()(conv);
    x[i] = conv * sig;
}
const size_t row = size_t(t);
if (head >= uint(2 * HK)) {
    device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
    for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
    return;
}
\(qkStore)
""",
		header: csHeader, ensureRowContiguous: false)

	// Four consecutive outputs share seven input rows and four weights.
	// The final tile saves raw QKV rows 4, 5 and 6 of its seven-row window.
	// `slidingVecEnabled` swaps in `slidingVecKernel`.
	private static let slidingKernel =
		(slidingVecEnabled ? slidingVecKernel : nil) ?? slidingScalarKernel

	private static let slidingScalarKernel = MLXFast.metalKernel(
		name: "darkbloom_qwen4_gdn_prefill_slide4",
		inputNames: ["st", "xin", "w", "qs"],
		outputNames: ["qn", "kn", "vn", "cs"],
		source: slidingSource,
		header: csHeader, ensureRowContiguous: false)

	private static let slidingSource = """
constexpr int D = 128;
const uint lane = thread_index_in_simdgroup;
const uint t0 = 4 * threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.z;
const uint S = uint(xin_shape[1]);
const uint C = uint(2 * HK + HV) * D;
const uint c0 = head * D + lane * 4;
T tile[4][4];
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
    const uint c = c0 + uint(i);
    T rows[7], taps[4];
    for (int j = 0; j < 4; ++j) {
        taps[j] = w[c * w_strides[0] + j * w_strides[1]];
    }
    for (int j = 0; j < 7; ++j) {
        const uint r = t0 + uint(j);
        rows[j] = r < 3
            ? st[r * st_strides[1] + c * st_strides[2]]
            : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
    }
    if (t0 + 4 == S) {
        for (int j = 0; j < 3; ++j) cs[j * C + c] = rows[4 + j];
    }
    for (int u = 0; u < 4; ++u) {
        float acc = 0.0;
        for (int j = 0; j < 4; ++j) {
            acc += static_cast<float>(rows[u + j]) * taps[j];
        }
        const T conv = static_cast<T>(acc);
        const T sig = Qwen4PreworkSigmoid()(conv);
        tile[u][i] = conv * sig;
    }
}
#pragma clang loop unroll(full)
for (int u = 0; u < 4; ++u) {
    const size_t row = size_t(t0 + uint(u));
    const thread T* x = tile[u];
    if (head >= uint(2 * HK)) {
        device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
        for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
        continue;
    }
    \(qkStore)
}
"""

	/// VEC: tiles past the first (the only one that reads the conv state)
	/// load each window row's four channels and each channel's four taps as
	/// one vector where the views are unit-stride, instead of 28 + 16 scalar
	/// loads; the stride test runs once per tile, not per load. The same
	/// values reach the same fp32 conv sums, so the bits are the scalar
	/// kernel's (`prepareSliding` checks them against the unfused prework).
	/// M5 Max bench, 512 rows: 42.6 -> 30.1 us.
	/// `DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC=0` keeps the scalar loads.
	private static let slidingVecEnabled: Bool = {
		let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_SLIDE_VEC"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		return !["0", "false", "off", "no"].contains(raw ?? "")
	}()

	private static let slidingVecKernel: MLXFast.MLXFastKernel? = {
		let loads = """
T tile[4][4];
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
    const uint c = c0 + uint(i);
    T rows[7], taps[4];
    for (int j = 0; j < 4; ++j) {
        taps[j] = w[c * w_strides[0] + j * w_strides[1]];
    }
    for (int j = 0; j < 7; ++j) {
        const uint r = t0 + uint(j);
        rows[j] = r < 3
            ? st[r * st_strides[1] + c * st_strides[2]]
            : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
    }
"""
		let vecLoads = """
T tile[4][4];
T rows4[4][7], taps4[4][4];
if (t0 != 0 && xin_strides[2] == 1 && w_strides[1] == 1
    && (xin_strides[1] & 3) == 0 && (w_strides[0] & 3) == 0) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 7; ++j) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(
            xin + (t0 + uint(j) - 3) * xin_strides[1] + c0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) rows4[i][j] = v[i];
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const vec<T, 4> v =
            *(const device vec<T, 4>*)(w + (c0 + uint(i)) * w_strides[0]);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) taps4[i][j] = v[j];
    }
} else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const uint c = c0 + uint(i);
        for (int j = 0; j < 4; ++j) {
            taps4[i][j] = w[c * w_strides[0] + j * w_strides[1]];
        }
        for (int j = 0; j < 7; ++j) {
            const uint r = t0 + uint(j);
            rows4[i][j] = r < 3
                ? st[r * st_strides[1] + c * st_strides[2]]
                : xin[(r - 3) * xin_strides[1] + c * xin_strides[2]];
        }
    }
}
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
    const uint c = c0 + uint(i);
    thread const T* rows = rows4[i];
    thread const T* taps = taps4[i];
"""
		guard slidingSource.components(separatedBy: loads).count == 2 else { return nil }
		return MLXFast.metalKernel(
			name: "darkbloom_qwen4_gdn_prefill_slide4_vec",
			inputNames: ["st", "xin", "w", "qs"],
			outputNames: ["qn", "kn", "vn", "cs"],
			source: slidingSource.replacingOccurrences(of: loads, with: vecLoads),
			header: csHeader, ensureRowContiguous: false)
	}()

	private static func streamKernel(_ name: String, _ source: String) -> MLXFast.MLXFastKernel {
		MLXFast.metalKernel(
			name: "darkbloom_qwen4_gdn_prefill_slide4_stream" + name, inputNames: ["st", "xin", "w", "qs"],
			outputNames: ["qn", "kn", "vn", "cs"], source: source, header: slidingStreamHeader, ensureRowContiguous: false, mathMode: .safe)
	}
	private static let slidingStreamKernel = streamKernel("", slidingStreamSource)
	/// The streamed rows read and written from addresses worked out once a threadgroup, in vectors, with the four steps written out. A threadgroup that
	/// reads the kept rows, or any other layout, goes the old way. Same arithmetic, same order; serves once `prepareSliding` finds equal bits.
	/// Only with `DARKBLOOM_QWEN4_GDN_PREFILL_NEAR=1`: whole prompts are no shorter with it.
	private static let slidingNearKernel: MLXFast.MLXFastKernel? = {
		guard Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_NEAR"] == "1", let source = Qwen4ExpWideWindows.edited(slidingStreamSource, [
("""
vec<T, 4> r0 = q4_load_row<T>(fast, t0 + 0, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> r1 = q4_load_row<T>(fast, t0 + 1, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> r2 = q4_load_row<T>(fast, t0 + 2, c0, st, ss1, ss2, xin, xs1, xs2);
""", """
// Where the row behind this group's first three begins (`fast`: t0 is not 0) and how far apart rows lie, in vectors.
const device vec<T, 4>* const near = (const device vec<T, 4>*)(xin + (fast ? int64_t(t0) * xs1 : 0) + c0);
const int apart = int(xs1 >> 2);
vec<T, 4> r0 = fast ? near[-3 * apart] : q4_load_row<T>(false, t0 + 0, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> r1 = fast ? near[-2 * apart] : q4_load_row<T>(false, t0 + 1, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> r2 = fast ? near[-apart] : q4_load_row<T>(false, t0 + 2, c0, st, ss1, ss2, xin, xs1, xs2);
"""),
("""
  const vec<T, 4> r3 = q4_load_row<T>(fast, t0 + uint(u) + 3, c0, st, ss1, ss2, xin, xs1, xs2);
""", """
  const vec<T, 4> r3 = fast ? near[u * apart] : q4_load_row<T>(false, t0 + uint(u) + 3, c0, st, ss1, ss2, xin, xs1, xs2);
"""),
("""
#pragma clang loop unroll(disable)
for (int u = 0; u < 4; ++u) {
""", """
// Where the group's first results go; the arrays are the launch's own, a lane's four values begin at a multiple of eight bytes.
device vec<T, 4>* const v_to = (device vec<T, 4>*)(vn + (int(t0) * HV + int(head) - 2 * HK) * D + int(lane) * 4);
device vec<T, 4>* const qk_to = (device vec<T, 4>*)((head < uint(HK) ? qn : kn) + (int(t0) * HK + int(head % uint(HK))) * D + int(lane) * 4);
#pragma clang loop unroll(full)
for (int u = 0; u < 4; ++u) {
"""),
("""
  const size_t row = size_t(t0 + uint(u));
  if (head >= uint(2 * HK)) {
    device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
    if (fast) *(device vec<T, 4>*)dst = vec<T, 4>(x[0], x[1], x[2], x[3]);
    else { for (int i = 0; i < 4; ++i) dst[i] = x[i]; }
    continue;
  }
""", """
  if (head >= uint(2 * HK)) {
    v_to[u * (HV * D / 4)] = vec<T, 4>(x[0], x[1], x[2], x[3]);
    continue;
  }
"""),
("""
device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
for (int i = 0; i < 4; i++) {
    T y = x[i] * inv;
    if (is_q) { y = y * scale; }
    dst[i] = y;
}
""", """
vec<T, 4> y;
for (int i = 0; i < 4; i++) {
    y[i] = x[i] * inv;
    if (is_q) { y[i] = y[i] * scale; }
}
qk_to[u * (HK * D / 4)] = y;
"""),
		]) else { return nil }
		return streamKernel("_near", source)
	}()
	nonisolated(unsafe) private static var useNear = false

	private static let slidingStreamSource = """
constexpr int D = 128;
const uint lane = thread_index_in_simdgroup;
const uint t0 = 4 * threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.z;
const uint S = uint(xin_shape[1]);
const uint C = uint(2 * HK + HV) * D;
const uint c0 = head * D + lane * 4;
const int64_t ss1 = int64_t(st_strides[1]), ss2 = int64_t(st_strides[2]);
const int64_t xs1 = int64_t(xin_strides[1]), xs2 = int64_t(xin_strides[2]);
const int64_t ws0 = int64_t(w_strides[0]), ws1 = int64_t(w_strides[1]);
const bool fast = (t0 != 0 && xs2 == 1 && ws1 == 1 && (xs1 & 3) == 0 && (ws0 & 3) == 0
    && (reinterpret_cast<ulong>(xin) & 7ul) == 0 && (reinterpret_cast<ulong>(w) & 7ul) == 0);
vec<T, 4> r0 = q4_load_row<T>(fast, t0 + 0, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> r1 = q4_load_row<T>(fast, t0 + 1, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> r2 = q4_load_row<T>(fast, t0 + 2, c0, st, ss1, ss2, xin, xs1, xs2);
vec<T, 4> tv[4];
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
  const uint c = c0 + uint(i);
  tv[i] = fast ? *(const device vec<T, 4>*)(w + c * ws0)
      : vec<T, 4>(w[c * ws0], w[c * ws0 + ws1], w[c * ws0 + 2 * ws1], w[c * ws0 + 3 * ws1]);
}
#pragma clang loop unroll(disable)
for (int u = 0; u < 4; ++u) {
  const vec<T, 4> r3 = q4_load_row<T>(fast, t0 + uint(u) + 3, c0, st, ss1, ss2, xin, xs1, xs2);
  T x[4];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const vec<T, 4> tvi = tv[i];
    float acc = 0.0f;
    acc += static_cast<float>(r0[i]) * static_cast<float>(tvi[0]);
    acc += static_cast<float>(r1[i]) * static_cast<float>(tvi[1]);
    acc += static_cast<float>(r2[i]) * static_cast<float>(tvi[2]);
    acc += static_cast<float>(r3[i]) * static_cast<float>(tvi[3]);
    const T conv = static_cast<T>(acc);
    x[i] = conv * Qwen4PreworkSigmoid()(conv);
  }
  r0 = r1; r1 = r2; r2 = r3;
  const size_t row = size_t(t0 + uint(u));
  if (head >= uint(2 * HK)) {
    device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
    if (fast) *(device vec<T, 4>*)dst = vec<T, 4>(x[0], x[1], x[2], x[3]);
    else { for (int i = 0; i < 4; ++i) dst[i] = x[i]; }
    continue;
  }
  \(qkStore)
}
if (t0 + 4 == S) {
  if (fast) {
    *(device vec<T, 4>*)(cs + 0 * C + c0) = r0;
    *(device vec<T, 4>*)(cs + 1 * C + c0) = r1;
    *(device vec<T, 4>*)(cs + 2 * C + c0) = r2;
  } else {
    for (int i = 0; i < 4; ++i) {
      const uint c = c0 + uint(i);
      cs[0 * C + c] = r0[i]; cs[1 * C + c] = r1[i]; cs[2 * C + c] = r2[i];
    }
  }
}
"""

	private static let slidingStreamHeader = csHeader + """
template <typename U>
METAL_FUNC vec<U, 4> q4_load_row(
    bool fast, uint r, uint c0,
    const device U* st, int64_t ss1, int64_t ss2,
    const device U* xin, int64_t xs1, int64_t xs2) {
  if (fast) return *(const device vec<U, 4>*)(xin + (r - 3) * xs1 + c0);
  vec<U, 4> v;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const uint c = c0 + uint(i);
    v[i] = r < 3 ? st[r * ss1 + c * ss2] : xin[(r - 3) * xs1 + c * xs2];
  }
  return v;
}
"""

	private static let csHeader = """
struct Qwen4PreworkSigmoid {
  template <typename U>
  U operator()(U x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
"""

	private static let qkStore = """
T total = static_cast<T>(0);
for (int i = 0; i < 4; i++) {
    const T squared = x[i] * x[i];
    total = squared + total;
}
total = static_cast<T>(simd_sum(static_cast<float>(total)));
total = static_cast<T>(0) + total;
const T shifted = total + static_cast<T>(1e-6f);
const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
const bool is_q = head < uint(HK);
const T scale = qs[0];
device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
for (int i = 0; i < 4; i++) {
    T y = x[i] * inv;
    if (is_q) { y = y * scale; }
    dst[i] = y;
}
"""

	/// `(q, k, v)` `[1, S, H, 128]` from `qkv` `[1, S, 2·Hk·128 + Hv·128]`
	/// and the conv state `[1, K-1, C]`; nil where not covered.
	static func apply(
		convState: MLXArray, qkv: MLXArray, weight: MLXArray, bias: MLXArray?,
		keyHeads: Int, valueHeads: Int, keyDim: Int, valueDim: Int
	) -> (q: MLXArray, k: MLXArray, v: MLXArray)? {
		let channels = 2 * keyHeads * keyDim + valueHeads * valueDim
		guard isEnabled, Qwen4ExpFusions.isEnabled, Qwen4ExpGDNL2QK.isEnabled,
			GatedDeltaConvolution.isEnabled, Device.defaultDevice().deviceType == .gpu,
			ResidualRMSNorm.verifiedFamilies.contains(AffineQuantizedVectors.family()),
			bias == nil, keyDim == 128, valueDim == 128,
			qkv.ndim == 3, qkv.dim(0) == 1, qkv.dim(2) == channels, qkv.dtype == .bfloat16,
			convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
			convState.dim(2) == channels, convState.dtype == .bfloat16,
			weight.ndim == 3, weight.dim(0) == channels, weight.dim(1) == 4, weight.dim(2) == 1,
			weight.dtype == .bfloat16
		else { return nil }
		let steps = qkv.dim(1)
		let scale = MLXArray(pow(Float(keyDim), -0.5)).asType(.bfloat16).reshaped([1])
		let outputs = kernel(
			[convState, qkv, weight, scale],
			template: [("T", qkv.dtype), ("HK", keyHeads), ("HV", valueHeads)],
			grid: (32, steps, 2 * keyHeads + valueHeads), threadGroup: (32, 1, 1),
			outputShapes: [
				[1, steps, keyHeads, keyDim], [1, steps, keyHeads, keyDim],
				[1, steps, valueHeads, valueDim],
			],
			outputDTypes: [qkv.dtype, qkv.dtype, qkv.dtype])
		return (outputs[0], outputs[1], outputs[2])
	}

	private static let kernel = MLXFast.metalKernel(
		name: "darkbloom_qwen4_gdn_prefill_prework",
		inputNames: ["st", "xin", "w", "qs"],
		outputNames: ["qn", "kn", "vn"],
		source: """
constexpr int D = 128;
constexpr int KEPT = 3;
const uint lane = thread_index_in_simdgroup;
const uint t = threadgroup_position_in_grid.y;
const uint head = threadgroup_position_in_grid.z;
const uint S = uint(xin_shape[1]);
if (t >= S || head >= uint(2 * HK + HV)) { return; }
// Channels of this head: q heads, then k heads, then v heads.
const uint c0 = head * D + lane * 4;
T x[4];
for (int i = 0; i < 4; i++) {
    const uint c = c0 + uint(i);
    // `GatedDeltaConvolution`: rows t ..< t + 4 of [state; window].
    float acc = 0.0;
    for (int j = 0; j < KEPT + 1; ++j) {
        const int r = int(t) + j;
        const T value = r < KEPT
            ? st[r * st_strides[1] + c * st_strides[2]]
            : xin[(r - KEPT) * xin_strides[1] + c * xin_strides[2]];
        acc += static_cast<float>(value) * w[c * w_strides[0] + j * w_strides[1]];
    }
    const T conv = static_cast<T>(acc);
    const T sig = Qwen4PreworkSigmoid()(conv);
    x[i] = conv * sig;
}
const size_t row = size_t(t);
if (head >= uint(2 * HK)) {
    device T* dst = vn + (row * HV + (head - 2 * HK)) * D + lane * 4;
    for (int i = 0; i < 4; i++) { dst[i] = x[i]; }
    return;
}
// `Qwen4ExpGDNL2QK`: `Square` at T, the lane total in order, then
// `Sum::simd_reduce` over bfloat16_t and the compiled tail.
T total = static_cast<T>(0);
for (int i = 0; i < 4; i++) {
    const T squared = x[i] * x[i];
    total = squared + total;
}
total = static_cast<T>(simd_sum(static_cast<float>(total)));
total = static_cast<T>(0) + total;
const T shifted = total + static_cast<T>(1e-6f);
const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
const bool is_q = head < uint(HK);
const T scale = qs[0];
device T* dst = (is_q ? qn : kn) + (row * HK + (is_q ? head : head - HK)) * D + lane * 4;
for (int i = 0; i < 4; i++) {
    T y = x[i] * inv;
    if (is_q) { y = y * scale; }
    dst[i] = y;
}
""",
		header: """
// MLX's `Sigmoid` functor exactly (`metal::precise::exp`).
struct Qwen4PreworkSigmoid {
  template <typename U>
  U operator()(U x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
""",
		ensureRowContiguous: false)
}

// A prompt recurrence only. The existing sequence selector (including its
// shared fallback) is the opponent and remains the default on any failure.
private struct PromptDelta {
	let q, k, v, a, b, state: MLXArray

	private typealias Launch = MLXFast.MLXFastKernel.Launch
	private static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PROMPT_XOR")
	// The first half of the recurrence can overlap a second projection.
	// Timing the recurrence alone misses the benefit of leaving room for it.
	private static let preferTwoRows = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_HALF_TWO_ROWS")
	private static let ilpEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PROMPT_ILP")
	/// Two value rows per lane (`mrSource`): one k/q load and widening serves
	/// both rows. Kill: DARKBLOOM_QWEN4_GDN_PROMPT_MR=0.
	private static let mrEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PROMPT_MR")
	/// `DARKBLOOM_QWEN4_GDN_PROMPT_TG32`: `1` serves the 32-group ILP layout once it is bit-exact,
	/// without a timing race (same per-lane order, one 1,024-thread group per head); `race` races
	/// it at 0.99 against the current winner instead. Unset: not built.
	private static let tg32Mode: String = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PROMPT_TG32"]?
		.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
	/// From `15b2940f` (akki-rock05): 256 steps, two rows a lane, two SIMD groups a threadgroup instead of four, and neighbouring threadgroups on
	/// different heads. Serves after its bit check in the split window (`checkHalves`), without a race: that one ended at 0.9999 and does not see
	/// what the whole prompt gains. `DARKBLOOM_QWEN4_GDN_HALF_ALTERNATE=0`: no; `race`: only if it wins there.
	private static let alternateMode =
		(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_HALF_ALTERNATE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	private static let lock = NSLock()
	nonisolated(unsafe) private static var prepared: (Device, [Int: Launch])?
	nonisolated(unsafe) private static var trialHalf: Launch?  // at load, during `checkHalves`: serves 256 steps
	/// The first half's four rows a lane with the sums for y shared by the lanes (`sharedSource`), once it gives the rows and the state of the plain
	/// recurrence cold, warm and continued; then `checkHalves` compares the split windows with it. `DARKBLOOM_QWEN4_GDN_PROMPT_SHARED_SUMS=0`: no.
	nonisolated(unsafe) private static var sharedFour: Launch?
	private static func checkShared(_ layer: Qwen35GatedDeltaNet, _ probes: [Probe]) {
		guard mrEnabled, fourFirst, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PROMPT_SHARED_SUMS") else { return }
		let launch = sharedKernel.prepare(
			template: [("T", DType.bfloat16), ("STEPS", 256), ("KEEP_ZERO", false), ("R", 4), ("ALTERNATE", true)],
			grid: (32, 8, 32), threadGroup: (32, 1, 1),
			outputShapes: [[1, 256, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32])
		let same: Bool = (try? withError { fault -> Bool in
			for probe in probes {
				let got = probe.input.run(layer, launch)
				guard got.count == 2, try Qwen4ExpGDNPrefill.sameBits(got, probe.reference) else { return false }
				try fault.check()
			}
			return true
		}) ?? false
		if same { lock.withLock { sharedFour = launch } }
		FileHandle.standardError.write(Data("[qwen4-gdn-prompt-xor] T=256 shared sums, four rows: \(same ? "bit-exact, stand in" : "differ, off")\n".utf8))
	}
	// The first recurrence shares the GPU with a much larger projection than the second.
	// Four rows per lane halve the number of resident SIMD groups needed to cover it.
	private static let fourFirst = Qwen4ExpPrefillDense.delayZ
	nonisolated(unsafe) private static var inputHalf: Launch?
	/// The second half's recurrence closes one sum a lane (`oneSumKernel`), once its rows, its state and the same split windows match.
	/// `DARKBLOOM_QWEN4_GDN_HALF_ONE_SUM=0`: no.
	private static let oneSum = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_HALF_ONE_SUM")

	/// Whole split windows against each other, as the prompt runs them: the first half's recurrence beside the second half's projection, the
	/// second's beside the first half's output. `run` gives the outputs of window `i` of three, by the launch that is set here.
	static func checkHalves(_ run: (Int) -> [MLXArray]) {
		guard enabled, mrEnabled, !["0", "false", "off", "no"].contains(alternateMode),
			let (device, winners) = lock.withLock({ prepared }), device == Device.defaultDevice(), winners[256] != nil
		else { return }
		func say(_ text: String) {
			FileHandle.standardError.write(Data("[qwen4-gdn-prompt-xor] T=256 halves, two SIMD groups, alternating heads: \(text)\n".utf8))
		}
		let other = mrKernel.prepare(
			template: [("T", DType.bfloat16), ("STEPS", 256), ("KEEP_ZERO", false), ("R", 2), ("ALTERNATE", true)],
			grid: (32, 16, 32), threadGroup: (32, 2, 1),
			outputShapes: [[1, 256, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32])
		let shared = lock.withLock { sharedFour }
		let first = fourFirst ? shared ?? firstKernel.prepare(
			template: [("T", DType.bfloat16), ("STEPS", 256), ("KEEP_ZERO", false), ("R", 4), ("ALTERNATE", true)],
			grid: (32, 8, 32), threadGroup: (32, 1, 1),
			outputShapes: [[1, 256, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32]) : nil
		var second = other
		func trial(_ alternate: Bool, _ i: Int) -> [MLXArray] {
			let served = lock.withLock {
				defer {
					trialHalf = alternate ? second : nil
					inputHalf = alternate ? first : nil
				}
				return inputHalf
			}
			defer {
				lock.withLock {
					trialHalf = nil
					inputHalf = served
				}
			}
			return run(i)
		}
		do {
			let serves = try withError { fault -> Bool in
				for i in 0 ..< 3 {
					let now = trial(false, i), next = trial(true, i)
					guard !now.isEmpty, now.count == next.count, try Qwen4ExpGDNPrefill.sameBits(next, now) else {
						say("window \(i) differs, off")
						return false
					}
					try fault.check()
				}
				let faster = try alternateMode != "race" || Qwen4ExpKernelChoice.preferAlternative(
					"GDN halves in two groups, alternating heads", outputs: 3, trials: 24, cutoff: 1.0
				) { alternate, i in trial(alternate, i) }
				try fault.check()
				return faster
			}
			if serves {
				var now = winners
				now[256] = other
				lock.withLock {
					prepared = (device, now)
					inputHalf = first
				}
				if first != nil { say("four rows per lane beside input\(shared != nil ? ", shared sums" : ""), checked") }
			}
			say(serves ? "bit-exact, serves" : "stays out")
			guard serves, oneSum else { return }
			guard let launch = oneSumKernel?.prepare(
				template: [("T", DType.bfloat16), ("STEPS", 256), ("KEEP_ZERO", false), ("R", 2), ("ALTERNATE", true)],
				grid: (32, 16, 32), threadGroup: (32, 2, 1),
				outputShapes: [[1, 256, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32])
			else { return say("one sum a lane: no kernel, off") }
			second = launch
			let same = try withError { fault -> Bool in
				// First the raw rows and the state: a window shows the rows only through the norm and the output's product, which can round a bit away.
				var state = MLXArray.zeros([1, 32, 128, 128], dtype: .float32)
				for i in 0 ..< 3 {
					func noise(_ c: Int, _ shape: [Int]) -> MLXArray { MLXRandom.normal(shape, key: MLXRandom.key(UInt64(27600 + 8 * i + c))) }
					let rows = [
						(noise(0, [1, 256, 16, 128]) * 0.09).asType(.bfloat16), (noise(1, [1, 256, 16, 128]) * 0.09).asType(.bfloat16),
						(noise(2, [1, 256, 32, 128]) * Float(i + 1)).asType(.bfloat16),
						sigmoid(noise(3, [1, 256, 32]) + 3), sigmoid(noise(4, [1, 256, 32])), state,
					]
					let now = other(rows), next = launch(rows)
					guard now.count == 2, try Qwen4ExpGDNPrefill.sameBits(next, now) else { return false }
					try fault.check()
					state = now[1]
				}
				for i in 0 ..< 3 {
					let now = trial(false, i), next = trial(true, i)
					guard !now.isEmpty, now.count == next.count, try Qwen4ExpGDNPrefill.sameBits(next, now) else { return false }
					try fault.check()
				}
				return true
			}
			if same {
				var now = winners
				now[256] = launch
				lock.withLock { prepared = (device, now) }
			}
			let four = lock.withLock { inputHalf != nil }
			say("one sum a lane: " + (same ? "bit-exact, serves the second half" : "differs, off")
				+ "; the first half has \(four ? "four" : "two") rows per lane" + (four && shared != nil ? ", shared sums" : ""))
		} catch { say("load check failed, off") }
	}

	static func reset() {
		lock.withLock {
			prepared = nil
			inputHalf = nil
			sharedFour = nil
		}
	}

	private func incumbent(_ layer: Qwen35GatedDeltaNet) -> (MLXArray, MLXArray) {
		Qwen4ExpGDNPrefillSeq.update(
			q: q, k: k, v: v, a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias, state: state)
			?? gatedDeltaUpdate(
				q: q, k: k, v: v, a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias,
				state: state, mask: nil, useBlockedSeq: true)
	}

	private func matches(_ t: Int) -> Bool {
		q.shape == [1, t, 16, 128] && k.shape == q.shape && v.shape == [1, t, 32, 128]
			&& a.shape == [1, t, 32] && b.shape == a.shape
			&& q.dtype == .bfloat16 && k.dtype == .bfloat16 && v.dtype == .bfloat16
			&& a.dtype == .bfloat16 && b.dtype == .bfloat16
			&& state.shape == [1, 32, 128, 128] && state.dtype == .float32
	}

	private func run(_ layer: Qwen35GatedDeltaNet, _ launch: Launch) -> [MLXArray] {
		let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias)
		guard gates.g.dtype == .float32, gates.beta.dtype == .float32,
			gates.g.shape == a.shape, gates.beta.shape == b.shape
		else { return [] }
		return launch([q, k, v, gates.g, gates.beta, state])
	}

	func update(_ layer: Qwen35GatedDeltaNet, besideInput: Bool = false) -> (MLXArray, MLXArray) {
		let t = q.dim(1)
		if Self.enabled, t == 256 || t == 512,
			let (device, winners, trial) = Self.lock.withLock({
				Self.prepared.map { ($0.0, $0.1, (besideInput ? Self.inputHalf : nil) ?? Self.trialHalf) }
			}),
			let launch = (t == 256 ? trial : nil) ?? winners[t], device == Device.defaultDevice(), matches(t)
		{
			let out = run(layer, launch)
			if out.count == 2 { return (out[0], out[1]) }
		}
		return incumbent(layer)
	}

	// Run after the ordinary split/whole parity check, never while building
	// a request. Each token length must qualify on its own device.
	static func prepare(_ layer: Qwen35GatedDeltaNet) {
		let device = Device.defaultDevice()
		guard enabled, device.deviceType == .gpu, Qwen4ExpGDNPrefill.isEnabled,
			Qwen4ExpGDNPrefillSeq.enabledInProcess, Qwen4ExpFusions.isEnabled,
			Qwen4ExpGDNBlockedSeq.isEnabled(), Qwen4ExpGDNPacked.isEnabled(),
			!Qwen4ExpGDNPipelined.isEnabled(), layer.hasFusedInputProjection,
			layer.numKHeads == 16, layer.numVHeads == 32, layer.headKDim == 128,
			layer.headVDim == 128, layer.convDim == 8192, layer.convKernelSize == 4,
			layer.hiddenSize == 2048
		else { return }
		CBv2DeferredHostFill.resolveBeforeEvaluation()
		var winners = [Int: Launch]()
		for t in [256, 512] {
			guard let probes = try? withError({ error in
				try samples(layer, t, error)
			}), probes.count == 3 else { continue }
			var prior = "incumbent"
			var candidates: [(label: String, launch: () throws -> Launch)] = [
				("8", {
					kernel.prepare(
						template: [("T", DType.bfloat16), ("STEPS", t), ("LANES", 8)],
						grid: (32, 32, 32), threadGroup: (32, 4, 1),
						outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
						outputDTypes: [.bfloat16, .float32])
				}),
				("16", {
					kernel.prepare(
						template: [("T", DType.bfloat16), ("STEPS", t), ("LANES", 16)],
						grid: (32, 64, 32), threadGroup: (32, 4, 1),
						outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
						outputDTypes: [.bfloat16, .float32])
				}),
			]
			if ilpEnabled {
				var layouts: [(String, Bool, Int)] = [
					("ilp-k0-tg4", true, 4),
					("ilp-k0-tg8", true, 8),
					("ilp-n0-tg4", false, 4),
					("ilp-n0-tg8", false, 8),
				]
				if tg32Mode == "1" || tg32Mode == "race" {
					layouts.append(("ilp-n0-tg32", false, 32))
				}
				for (tag, keepZero, tgY) in layouts {
					candidates.append((tag, {
						ilpKernel.prepare(
							template: [
								("T", DType.bfloat16), ("STEPS", t), ("KEEP_ZERO", keepZero),
							],
							grid: (32, 32, 32), threadGroup: (32, tgY, 1),
							outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
							outputDTypes: [.bfloat16, .float32])
					}))
				}
			}
			if mrEnabled {
				for (tag, keepZero, tgY) in [
					("mr2-k0-tg4", true, 4),
					("mr2-n0-tg4", false, 4),
					("mr2-n0-tg8", false, 8),
				] {
					candidates.append((tag, {
						mrKernel.prepare(
							template: [
								("T", DType.bfloat16), ("STEPS", t), ("KEEP_ZERO", keepZero),
								("R", 2), ("ALTERNATE", false),
							],
							grid: (32, 16, 32), threadGroup: (32, tgY, 1),
							outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
							outputDTypes: [.bfloat16, .float32])
					}))
				}
			}
			// Share four iterations of the loop body, with a single row
			// per lane. Test after the alternatives that share K and Q.
			if ilpEnabled, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PROMPT_ILP4") {
				candidates.append(("ilp4-n0-tg4", {
					stripKernel.prepare(
						template: [("T", DType.bfloat16), ("STEPS", t), ("KEEP_ZERO", false)],
						grid: (32, 32, 32), threadGroup: (32, 4, 1),
						outputShapes: [[1, t, 32, 128], [1, 32, 128, 128]],
						outputDTypes: [.bfloat16, .float32])
				}))
			}
			// At 256 steps this one serves once its bits match, so the others need no race there.
			if preferTwoRows, t == 256, tg32Mode != "1", let i = candidates.firstIndex(where: { $0.0 == "mr2-n0-tg4" }) {
				candidates = [candidates[i]]
			}
			for cand in candidates {
				let lanes = cand.label
				do {
					let winner = try withError { error -> Launch? in
						let launch = try cand.launch()
						try error.check()
						for (i, probe) in probes.enumerated() {
							let got = probe.input.run(layer, launch)
							try error.check()
							guard got.count == 2 else { return nil }
							try checkedEval(got)
							// Always compare to the unmodified recurrence, even for the second trial.
							guard try Qwen4ExpGDNPrefill.sameBits(got, probe.reference) else {
								let msg = "T=\(t) lanes=\(lanes) probe=\(i) mismatch, off"
								FileHandle.standardError.write(Data("[qwen4-gdn-prompt-xor] \(msg)\n".utf8))
								return nil
							}
						}
						let pinned = (lanes == "ilp-n0-tg32" && tg32Mode == "1")
							|| (preferTwoRows && t == 256 && lanes == "mr2-n0-tg4" && tg32Mode != "1")
						if pinned {
							let msg = "T=\(t) lanes=\(lanes) bit-exact, pinned over \(prior)"
							FileHandle.standardError.write(Data("[qwen4-gdn-prompt-xor] \(msg)\n".utf8))
						}
						var faster = pinned
						if !pinned { faster = try Qwen4ExpKernelChoice.preferAlternative(
							"GDN prompt XOR T=\(t) lanes=\(lanes) vs \(prior)",
							outputs: 2, timeGraphConstruction: false,
							cutoff: lanes == "ilp-n0-tg32" ? 0.99 : 0.98
						) { alternative, i in
							let w = probes[i].input
							let result: [MLXArray]
							if let selected = alternative ? launch : winners[t] {
								result = w.run(layer, selected)
							} else {
								let ref = w.incumbent(layer)
								result = [ref.0, ref.1]
							}
							try error.check()
							return result
						} }
						try error.check()
						return faster ? launch : nil
					}
					if let winner {
						winners[t] = winner
						prior = "\(lanes)"
					}
				} catch {
					let msg = "T=\(t) lanes=\(lanes) load check failed, off"
					FileHandle.standardError.write(Data("[qwen4-gdn-prompt-xor] \(msg)\n".utf8))
				}
			}
			if t == 256 { checkShared(layer, probes) }
		}
		lock.withLock {
			prepared = (device, winners)
			inputHalf = nil
		}
	}

	private typealias Probe = (input: PromptDelta, reference: [MLXArray])

	// Real projection and convolution, then cold, warm and continuation states.
	private static func samples(_ layer: Qwen35GatedDeltaNet, _ t: Int, _ error: ErrorBox) throws
		-> [Probe]
	{
		var probes = [Probe]()
		var continuation: (conv: MLXArray, state: MLXArray)?
		for i in 0 ..< 3 {
			let seed = UInt64(27100 + t * 10 + i * 3)
			let x = (MLXRandom.normal([1, t, 2048], key: MLXRandom.key(seed))
				* Float(i + 1) * 0.5).asType(.bfloat16)
			let conv = continuation?.conv ?? (i == 0
				? MLXArray.zeros([1, 3, 8192], dtype: .bfloat16)
				: MLXRandom.normal([1, 3, 8192], key: MLXRandom.key(seed + 1)).asType(.bfloat16))
			let state = continuation?.state ?? (i == 0
				? MLXArray.zeros([1, 32, 128, 128], dtype: .float32)
				: MLXRandom.normal([1, 32, 128, 128], key: MLXRandom.key(seed + 2)) * 0.1)
			let p = layer.projectInputs(x, B: 1, S: t)
			guard let z = Qwen4ExpGDNPrefillPrework.applyWithConvState(
				convState: conv, qkv: p.qkv, weight: layer.conv1d.weight,
				bias: layer.conv1d.bias, keyHeads: 16, valueHeads: 32,
				keyDim: 128, valueDim: 128)
			else { return [] }
			let w = PromptDelta(q: z.q, k: z.k, v: z.v, a: p.a, b: p.b, state: state)
			try error.check()
			guard w.matches(t) else { return [] }
			try checkedEval(w.q, w.k, w.v, w.a, w.b, w.state)
			let ref = w.incumbent(layer)
			try error.check()
			try checkedEval(ref.0, ref.1)
			if i == 1 {
				let history = z.convState ?? contiguous(p.qkv[0..., (t - 3)..., 0...])
				try checkedEval(history)
				continuation = (history, ref.1)
			}
			probes.append((w, [ref.0, ref.1]))
		}
		return probes
	}

	private static let kernel = MLXFast.metalKernel(
		name: "qwen4_gdn_prompt_xor",
		inputNames: ["q", "k", "v", "g", "beta", "state_in"],
		outputNames: ["y", "state_out"], source: source,
		header: "#include <metal_stdlib>\nusing namespace metal;\n",
		ensureRowContiguous: true, mathMode: .safe)

	private static let ilpKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_prompt_xor_ilp",
		inputNames: ["q", "k", "v", "g", "beta", "state_in"],
		outputNames: ["y", "state_out"], source: ilpSource,
		header: ilpHeader,
		ensureRowContiguous: true, mathMode: .safe)

	private static let stripKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_prompt_xor_strip",
		inputNames: ["q", "k", "v", "g", "beta", "state_in"],
		outputNames: ["y", "state_out"], source: ilpSource.replacingOccurrences(of: "unroll_count(8)", with: "unroll_count(4)"),
		header: ilpHeader,
		ensureRowContiguous: true, mathMode: .safe)

	private static let mrKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_prompt_xor_mr",
		inputNames: ["q", "k", "v", "g", "beta", "state_in"],
		outputNames: ["y", "state_out"], source: mrSource,
		header: ilpHeader,
		ensureRowContiguous: true, mathMode: .safe)

	// One group per threadgroup, so alternate heads every group. Keep each row's
	// compensated sums, reduction order and delayed output unchanged.
	private static let firstKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_prompt_first_four",
		inputNames: ["q", "k", "v", "g", "beta", "state_in"],
		outputNames: ["y", "state_out"],
		source: mrSource.replacingOccurrences(of: "unroll_count(4)", with: "unroll_count(1)")
			.replacingOccurrences(of: "thread_position_in_grid.y >> 1u", with: "thread_position_in_grid.y"),
		header: ilpHeader, ensureRowContiguous: true, mathMode: .safe)

	// `mrSource` with four rows a lane, in blocks of four steps. There every lane formed every sum for y, and one of eight wrote them. Here the lanes share
	// the rows and steps of a block, each keeps one sum on the way and writes two values a block, and a lane forms one row's correction, not all four.
	// Operations a lane and block: 1,840 for 2,032. Every sum has the terms and the tree of `mrSource`; the two sides of an addition may change places.
	private static let sharedKernel = MLXFast.metalKernel(
		name: "qwen4_gdn_prompt_xor_block",
		inputNames: ["q", "k", "v", "g", "beta", "state_in"], outputNames: ["y", "state_out"], source: sharedSource,
		header: ilpHeader.replacingOccurrences(of: "METAL_FUNC float qwen4_", with: "[[clang::always_inline]] METAL_FUNC float qwen4_"),
		ensureRowContiguous: true, mathMode: .safe)
	private static let sharedSource = """
static_assert(STEPS % 4 == 0 && R == 4, "prompt geometry");
const uint lane = thread_index_in_simdgroup;
// Neighbouring threadgroups take different heads: for a fixed y this is a permutation of the 32 heads.
const uint hv = thread_position_in_grid.z ^ (ALTERNATE ? thread_position_in_grid.y : 0u);
const uint lr = lane & 7u, loc = lr & uint(R - 1), d = lr * 16u;
const uint row0 = hv * 128u + (thread_position_in_grid.y * 4u + (lane >> 3)) * uint(R);
// Registers r hold row loc ^ r: a lane forms the correction of its registers 0 and gets the others from its neighbours.
const bool four = (lr & 4u) != 0u;
float4 s[R][4];
_Pragma("clang loop unroll(full)")
for (uint r = 0; r < uint(R); ++r) {
  const device float4* from = (const device float4*)(state_in + (row0 + (loc ^ r)) * 128u + d);
  _Pragma("clang loop unroll(full)")
  for (int c = 0; c < 4; ++c) s[r][c] = from[c];
}
const device T* kp = k + (hv >> 1) * 128u + d; const device T* qp = q + (hv >> 1) * 128u + d;
const device T* vp = v + row0 + loc; const device float* gp = g + hv; const device float* bp = beta + hv;
// Of every four steps a lane writes two.
device T* yp = y + row0 + loc + (lr >> 2u) * 4096u;
_Pragma("clang loop unroll(disable)")
for (int b = 0; b < STEPS / 4; ++b) {
  float e[4];
  _Pragma("clang loop unroll(full)")
  for (int t = 0; t < 4; ++t) {
    // A read asked for where its value is used holds up the chain from step to step, 11 % of the launch: so all of a step's values are read at its top.
    const uint4 k0 = *(const device uint4*)(kp + t * 2048), k1 = *(const device uint4*)(kp + t * 2048 + 8), q0 = *(const device uint4*)(qp + t * 2048), q1 = *(const device uint4*)(qp + t * 2048 + 8);
    const float gt = gp[t * 32], bt = bp[t * 32], vt = float(vp[t * 4096]);
    const float4 kf0 = float4(as_type<vec<T, 4>>(k0.xy)), kf1 = float4(as_type<vec<T, 4>>(k0.zw)), kf2 = float4(as_type<vec<T, 4>>(k1.xy)), kf3 = float4(as_type<vec<T, 4>>(k1.zw));
    const float4 qf0 = float4(as_type<vec<T, 4>>(q0.xy)), qf1 = float4(as_type<vec<T, 4>>(q0.zw)), qf2 = float4(as_type<vec<T, 4>>(q1.xy)), qf3 = float4(as_type<vec<T, 4>>(q1.zw));
    float m[R], o[R];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; ++r) m[r] = qwen4_kahan4x4_ilp<KEEP_ZERO>(s[r][0], s[r][1], s[r][2], s[r][3], gt, kf0, kf1, kf2, kf3);
    // The same tree over the eight lanes as three butterflies a row, in the engine's order.
    float z = m[0] + simd_shuffle_xor(m[1], ushort(1));
    const float z2 = m[R - 2] + simd_shuffle_xor(m[R - 1], ushort(1)); z += simd_shuffle_xor(z2, ushort(2));
    z += simd_shuffle_xor(z, ushort(4));
    const float own = (vt - z) * bt;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < R; ++r)
      o[r] = qwen4_update_dot4x4_ilp(s[r][0], s[r][1], s[r][2], s[r][3], kf0, kf1, kf2, kf3, qf0, qf1, qf2, qf3, r == 0 ? own : simd_shuffle_xor(own, ushort(r)));
    const float y2 = o[R - 2] + simd_shuffle_xor(o[R - 1], ushort(1));
    e[t] = (o[0] + simd_shuffle_xor(o[1], ushort(1))) + simd_shuffle_xor(y2, ushort(2));
  }
  // The last level of the sums of four steps at once: of two a lane keeps one step's and passes the other on.
  *yp = T((four ? e[1] : e[0]) + simd_shuffle_xor(four ? e[0] : e[1], ushort(4)));
  yp[8192] = T((four ? e[3] : e[2]) + simd_shuffle_xor(four ? e[2] : e[3], ushort(4)));
  yp += 4 * 4096; kp += 4 * 2048; qp += 4 * 2048; vp += 4 * 4096; gp += 128; bp += 128;
}
_Pragma("clang loop unroll(full)")
for (uint r = 0; r < uint(R); ++r) {
  device float4* to = (device float4*)(state_out + (row0 + (loc ^ r)) * 128u + d);
  _Pragma("clang loop unroll(full)")
  for (int c = 0; c < 4; ++c) to[c] = s[r][c];
}
"""

	/// `mrKernel` with two rows a lane, whose eight lanes close four sums a step: memory and output of both rows. There every lane takes part in
	/// every addition of all four trees, 12 shuffles and 12 additions. Here lane bit 0 chooses memory or output and bit 1 the row, so each level halves
	/// the sums a lane still holds: 4 shuffled values and 4 additions, and two broadcasts for the difference, which is formed once a row. Each
	/// addition has the same two operands as before, in one order or the other.
	private static let oneSumKernel: MLXFast.MLXFastKernel? = Qwen4ExpWideWindows.edited(mrSource, [
		("""
    float vt[R];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) vt[r] = float(v[t * 4096u + row0 + r]);

""", """
    const float vm = float(v[t * 4096u + row0 + ((lane & 2u) != 0u ? 1u : 0u)]);

"""),
		("""
    #pragma clang loop unroll(full)
    for (ushort m = 1; m < 8; m *= 2) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            mem[r] += simd_shuffle_xor(mem[r], m);
            pending[r] += simd_shuffle_xor(pending[r], m);
        }
    }

""", """
    const bool out = (lane & 1u) != 0u, second = (lane & 2u) != 0u;
    float2 own = out ? float2(pending[0], pending[1]) : float2(mem[0], mem[1]);
    const float2 other = out ? float2(mem[0], mem[1]) : float2(pending[0], pending[1]);
    own += quad_shuffle_xor(other, ushort(1));
    float sum = (second ? own.y : own.x) + quad_shuffle_xor(second ? own.x : own.y, ushort(2));
    sum += simd_shuffle_xor(sum, ushort(4));
    if (t != 0 && out && lr < 4u) y[(t - 1) * 4096u + row0 + (second ? 1u : 0u)] = T(sum);
    const float due = (vm - sum) * bt;
    const float deltas[2] = {quad_broadcast(due, 0), quad_broadcast(due, 2)};

"""),
		("""
        const float delta = (vt[r] - mem[r]) * bt;
        if (t != 0 && lr == 0) y[(t - 1) * 4096u + row0 + r] = T(pending[r]);

""", """
        const float delta = deltas[r];

"""),
		("static_assert(R == 2 || R == 4, ", "static_assert(R == 2, "),
	]).map { source in
		MLXFast.metalKernel(
			name: "qwen4_gdn_prompt_one_sum",
			inputNames: ["q", "k", "v", "g", "beta", "state_in"],
			outputNames: ["y", "state_out"], source: source,
			header: ilpHeader, ensureRowContiguous: true, mathMode: .safe)
	}

	// `ilpSource` with R value rows per lane: lane (lr, rg) of SIMD group y
	// keeps rows dv = (y * 4 + rg) * R + r, r < R, all with the same 16-key
	// slice (lr * 16). Each row's state, operations, order and butterflies
	// are ilpSource's; only the k/q loads and their widening are shared.
	private static let mrSource = """
static_assert(STEPS == 256 || STEPS == 512, "prompt geometry");
static_assert(R == 2 || R == 4, "rows per lane");
const uint lane = thread_index_in_simdgroup;
// ALTERNATE: the threadgroups of two SIMD groups at one z take different heads; for a fixed y this is a permutation of the 32 heads.
const uint hv = thread_position_in_grid.z ^ (ALTERNATE ? thread_position_in_grid.y >> 1u : 0u);
const uint lr = lane & 7u;
const uint d = lr * 16u;
const uint row0 = hv * 128u + (thread_position_in_grid.y * 4u + (lane >> 3)) * R;
const uint qk = (hv >> 1) * 128u + d;
float4 s[R][4];
float pending[R];
#pragma clang loop unroll(full)
for (int r = 0; r < R; ++r) {
    const uint base = (row0 + r) * 128u + d;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) s[r][c] = *(const device float4*)(state_in + base + 4 * c);
    pending[r] = 0.0f;
}
#pragma clang loop unroll_count(4)
for (uint t = 0; t < STEPS; ++t) {
    const uint off = t * 2048u + qk;
    const float gt = g[t * 32u + hv];
    const float bt = beta[t * 32u + hv];
    float vt[R];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) vt[r] = float(v[t * 4096u + row0 + r]);
    const uint4 kr0 = *(const device uint4*)(k + off);
    const uint4 kr1 = *(const device uint4*)(k + off + 8);
    const uint4 qr0 = *(const device uint4*)(q + off);
    const uint4 qr1 = *(const device uint4*)(q + off + 8);
    const float4 kf0 = float4(as_type<vec<T, 4>>(kr0.xy));
    const float4 kf1 = float4(as_type<vec<T, 4>>(kr0.zw));
    const float4 kf2 = float4(as_type<vec<T, 4>>(kr1.xy));
    const float4 kf3 = float4(as_type<vec<T, 4>>(kr1.zw));
    const float4 qf0 = float4(as_type<vec<T, 4>>(qr0.xy));
    const float4 qf1 = float4(as_type<vec<T, 4>>(qr0.zw));
    const float4 qf2 = float4(as_type<vec<T, 4>>(qr1.xy));
    const float4 qf3 = float4(as_type<vec<T, 4>>(qr1.zw));
    float mem[R];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        mem[r] = qwen4_kahan4x4_ilp<KEEP_ZERO>(
            s[r][0], s[r][1], s[r][2], s[r][3], gt, kf0, kf1, kf2, kf3);
    }
    #pragma clang loop unroll(full)
    for (ushort m = 1; m < 8; m *= 2) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            mem[r] += simd_shuffle_xor(mem[r], m);
            pending[r] += simd_shuffle_xor(pending[r], m);
        }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const float delta = (vt[r] - mem[r]) * bt;
        if (t != 0 && lr == 0) y[(t - 1) * 4096u + row0 + r] = T(pending[r]);
        pending[r] = qwen4_update_dot4x4_ilp(
            s[r][0], s[r][1], s[r][2], s[r][3], kf0, kf1, kf2, kf3,
            qf0, qf1, qf2, qf3, delta);
    }
}
#pragma clang loop unroll(full)
for (int r = 0; r < R; ++r) {
    float p = pending[r];
    p += simd_shuffle_xor(p, 1);
    p += simd_shuffle_xor(p, 2);
    p += simd_shuffle_xor(p, 4);
    if (lr == 0) y[(STEPS - 1) * 4096u + row0 + r] = T(p);
    const uint base = (row0 + r) * 128u + d;
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) *(device float4*)(state_out + base + 4 * c) = s[r][c];
}
"""

	private static let ilpHeader = """
#include <metal_stdlib>
using namespace metal;

// 4-way interleaved algebraically simplified exact Kahan over 4 contiguous
// 4-element chains: eliminates dead j=0/j=1 zero compensations and final j=3
// compensation update while exposing 4x ILP across independent chains.
template <bool KEEP_ZERO_ADD>
METAL_FUNC float qwen4_kahan4x4_ilp(
    thread float4& s0, thread float4& s1, thread float4& s2, thread float4& s3,
    float gt, float4 kf0, float4 kf1, float4 kf2, float4 kf3) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
    float cs0 = KEEP_ZERO_ADD ? (0.0f + (s0.x * kf0.x)) : (s0.x * kf0.x);
    float cs1 = KEEP_ZERO_ADD ? (0.0f + (s1.x * kf1.x)) : (s1.x * kf1.x);
    float cs2 = KEEP_ZERO_ADD ? (0.0f + (s2.x * kf2.x)) : (s2.x * kf2.x);
    float cs3 = KEEP_ZERO_ADD ? (0.0f + (s3.x * kf3.x)) : (s3.x * kf3.x);

    float p0 = s0.y * kf0.y, p1 = s1.y * kf1.y, p2 = s2.y * kf2.y, p3 = s3.y * kf3.y;
    float n0 = cs0 + p0, n1 = cs1 + p1, n2 = cs2 + p2, n3 = cs3 + p3;
    float cp0 = (n0 - cs0) - p0, cp1 = (n1 - cs1) - p1, cp2 = (n2 - cs2) - p2, cp3 = (n3 - cs3) - p3;
    cs0 = n0; cs1 = n1; cs2 = n2; cs3 = n3;

    p0 = s0.z * kf0.z; p1 = s1.z * kf1.z; p2 = s2.z * kf2.z; p3 = s3.z * kf3.z;
    float cr0 = p0 - cp0, cr1 = p1 - cp1, cr2 = p2 - cp2, cr3 = p3 - cp3;
    n0 = cs0 + cr0; n1 = cs1 + cr1; n2 = cs2 + cr2; n3 = cs3 + cr3;
    cp0 = (n0 - cs0) - cr0; cp1 = (n1 - cs1) - cr1; cp2 = (n2 - cs2) - cr2; cp3 = (n3 - cs3) - cr3;
    cs0 = n0; cs1 = n1; cs2 = n2; cs3 = n3;

    p0 = s0.w * kf0.w; p1 = s1.w * kf1.w; p2 = s2.w * kf2.w; p3 = s3.w * kf3.w;
    cs0 = cs0 + (p0 - cp0);
    cs1 = cs1 + (p1 - cp1);
    cs2 = cs2 + (p2 - cp2);
    cs3 = cs3 + (p3 - cp3);

    return (cs0 + cs1) + (cs2 + cs3);
}

METAL_FUNC float qwen4_update_dot4x4_ilp(
    thread float4& s0, thread float4& s1, thread float4& s2, thread float4& s3,
    float4 kf0, float4 kf1, float4 kf2, float4 kf3,
    float4 qf0, float4 qf1, float4 qf2, float4 qf3,
    float delta) {
    s0 += kf0 * delta; s1 += kf1 * delta; s2 += kf2 * delta; s3 += kf3 * delta;
    float o0 = s0.x * qf0.x; float o1 = s1.x * qf1.x; float o2 = s2.x * qf2.x; float o3 = s3.x * qf3.x;
    o0 += s0.y * qf0.y; o1 += s1.y * qf1.y; o2 += s2.y * qf2.y; o3 += s3.y * qf3.y;
    o0 += s0.z * qf0.z; o1 += s1.z * qf1.z; o2 += s2.z * qf2.z; o3 += s3.z * qf3.z;
    o0 += s0.w * qf0.w; o1 += s1.w * qf1.w; o2 += s2.w * qf2.w; o3 += s3.w * qf3.w;
    float ret;
    {
        #pragma clang fp reassociate(off)
        ret = (o0 + o1) + (o2 + o3);
    }
    return ret;
}
"""

	private static let ilpSource = """
static_assert(STEPS == 256 || STEPS == 512, "prompt geometry");
const uint lane = thread_index_in_simdgroup;
const uint hv = thread_position_in_grid.z;
const uint dv = thread_position_in_grid.y * 4u + (lane >> 3);
const uint lr = lane & 7u;
const uint d = lr * 16u;
const uint row = hv * 128u + dv;
const uint base = row * 128u + d;
const uint qk = (hv >> 1) * 128u + d;
float4 s0 = *(const device float4*)(state_in + base + 0);
float4 s1 = *(const device float4*)(state_in + base + 4);
float4 s2 = *(const device float4*)(state_in + base + 8);
float4 s3 = *(const device float4*)(state_in + base + 12);
float pending = 0.0f;
#pragma clang loop unroll_count(8)
for (uint t = 0; t < STEPS; ++t) {
    const uint off = t * 2048u + qk;
    const float gt = g[t * 32u + hv];
    const float bt = beta[t * 32u + hv];
    const float vt = float(v[t * 4096u + row]);
    const uint4 kr0 = *(const device uint4*)(k + off);
    const uint4 kr1 = *(const device uint4*)(k + off + 8);
    const uint4 qr0 = *(const device uint4*)(q + off);
    const uint4 qr1 = *(const device uint4*)(q + off + 8);
    const float4 kf0 = float4(as_type<vec<T, 4>>(kr0.xy));
    const float4 kf1 = float4(as_type<vec<T, 4>>(kr0.zw));
    const float4 kf2 = float4(as_type<vec<T, 4>>(kr1.xy));
    const float4 kf3 = float4(as_type<vec<T, 4>>(kr1.zw));
    float mem = qwen4_kahan4x4_ilp<KEEP_ZERO>(s0, s1, s2, s3, gt, kf0, kf1, kf2, kf3);
    mem += simd_shuffle_xor(mem, 1); pending += simd_shuffle_xor(pending, 1);
    mem += simd_shuffle_xor(mem, 2); pending += simd_shuffle_xor(pending, 2);
    mem += simd_shuffle_xor(mem, 4); pending += simd_shuffle_xor(pending, 4);
    const float delta = (vt - mem) * bt;
    if (t != 0 && lr == 0) y[(t - 1) * 4096u + row] = T(pending);
    pending = qwen4_update_dot4x4_ilp(
        s0, s1, s2, s3, kf0, kf1, kf2, kf3,
        float4(as_type<vec<T, 4>>(qr0.xy)), float4(as_type<vec<T, 4>>(qr0.zw)),
        float4(as_type<vec<T, 4>>(qr1.xy)), float4(as_type<vec<T, 4>>(qr1.zw)), delta);
}
pending += simd_shuffle_xor(pending, 1);
pending += simd_shuffle_xor(pending, 2);
pending += simd_shuffle_xor(pending, 4);
if (lr == 0) y[(STEPS - 1) * 4096u + row] = T(pending);
*(device float4*)(state_out + base + 0) = s0;
*(device float4*)(state_out + base + 4) = s1;
*(device float4*)(state_out + base + 8) = s2;
*(device float4*)(state_out + base + 12) = s3;
"""

	// Two or four contiguous four-element Kahan chains per lane.
	// Carry only the prior local output dot. Its shuffle levels can issue
	// beside the current memory dot, outside the state feedback chain.
	private static let source = """
static_assert(STEPS == 256 || STEPS == 512, "prompt geometry");
static_assert(alignof(packed_ushort4) == 2, "unaligned BF16 views");
static_assert(LANES == 8 || LANES == 16, "row geometry");
constexpr uint chains = 32 / LANES;
const uint lane = thread_index_in_simdgroup;
const uint hv = thread_position_in_grid.z;
const uint dv = thread_position_in_grid.y * chains + lane / LANES;
const uint d = (lane % LANES) * (4 * chains);
const uint row = hv * 128 + dv;
const uint base = row * 128 + d;
const uint qk = (hv / 2) * 128 + d;
float4 s[chains];
#pragma clang loop unroll(full)
for (int c = 0; c < chains; ++c) {
    for (int j = 0; j < 4; ++j) s[c][j] = state_in[base + c * 4 + j];
}
float pending = 0.0f;
#pragma clang loop unroll_count(2)
for (uint t = 0; t < STEPS; ++t) {
    const uint off = t * 2048 + qk;
    const float gt = g[t * 32 + hv];
    const float bt = beta[t * 32 + hv];
    const float vt = float(v[t * 4096 + row]);
    const device packed_ushort4* kp = (const device packed_ushort4*)(k + off);
    const device packed_ushort4* qp = (const device packed_ushort4*)(q + off);
    vec<T, 4> key[chains], query[chains];
    #pragma clang loop unroll(full)
    for (int c = 0; c < chains; ++c) {
        key[c] = as_type<vec<T, 4>>(ushort4(kp[c]));
        query[c] = as_type<vec<T, 4>>(ushort4(qp[c]));
    }
    float sums[4];
    #pragma clang loop unroll(full)
    for (int c = 0; c < chains; ++c) {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        float sum = 0.0f;
        float correction = 0.0f;
        for (int j = 0; j < 4; ++j) {
            s[c][j] = s[c][j] * gt;
            const float product = s[c][j] * float(key[c][j]);
            const float corrected = product - correction;
            const float next = sum + corrected;
            correction = (next - sum) - corrected;
            sum = next;
        }
        sums[c] = sum;
    }
    float mem = sums[0] + sums[1];
    if constexpr (LANES == 8) mem += sums[2] + sums[3];
    #pragma clang loop unroll(full)
    for (ushort mask = 1; mask < LANES; mask *= 2) {
        mem += simd_shuffle_xor(mem, mask);
        pending += simd_shuffle_xor(pending, mask);
    }
    const float delta = (vt - mem) * bt;
    if (t != 0 && lane % LANES == 0) y[(t - 1) * 4096 + row] = T(pending);
    float out[4];
    #pragma clang loop unroll(full)
    for (int c = 0; c < chains; ++c) {
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) {
            s[c][j] = s[c][j] + float(key[c][j]) * delta;
            sum += s[c][j] * float(query[c][j]);
        }
        out[c] = sum;
    }
    pending = out[0] + out[1];
    if constexpr (LANES == 8) pending += out[2] + out[3];
}
pending += simd_shuffle_xor(pending, 1);
pending += simd_shuffle_xor(pending, 2);
pending += simd_shuffle_xor(pending, 4);
if constexpr (LANES == 16) pending += simd_shuffle_xor(pending, 8);
if (lane % LANES == 0) y[(STEPS - 1) * 4096 + row] = T(pending);
#pragma clang loop unroll(full)
for (int c = 0; c < chains; ++c) {
    for (int j = 0; j < 4; ++j) state_out[base + c * 4 + j] = s[c][j];
}
"""
}
