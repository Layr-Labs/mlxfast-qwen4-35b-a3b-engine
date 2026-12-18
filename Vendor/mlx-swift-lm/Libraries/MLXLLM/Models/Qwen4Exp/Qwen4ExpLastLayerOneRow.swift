// Copyright © 2026 Eigen Labs / Darkbloom.
// Layer-39 1-row prompt frontier (load-time 0-ULP verified) & opt-in mid-prefill flushes.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpLastLayerOneRow {
  static let enabled: Bool = !["0", "false", "no", "off"].contains(
    Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_ONE_ROW"]?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "")

  @TaskLocal static var standalonePromptScope = false

  static var isActiveForPromptTail: Bool {
    enabled && standalonePromptScope && Qwen4ExpPromptTailHead.enabledInProcess
      && Qwen4ExpLastLayerTail.enabledInProcess && CBv2CertifiedTokenRequest.current == nil
  }

  static func withPromptScope<R>(
    inputs: MLXArray, inputEmbedding: MLXArray?, positionIds: MLXArray?, _ body: () -> R
  ) -> R {
    let ok = enabled && Qwen4ExpPromptTailHead.enabledInProcess && Qwen4ExpLastLayerTail.enabledInProcess
      && CBv2CertifiedTokenRequest.current == nil && inputs.ndim == 2 && inputs.dim(0) == 1
      && inputs.dim(1) >= Qwen4ExpLastLayerTail.minimumWidth && inputEmbedding == nil
      && positionIds == nil && Qwen4ExpStageRepeat.spec == nil
      && !Qwen4ExpDecodeProfile.evaluatingHooksArmed && !Qwen4ExpDecodeProfile.coarseEnabled()
      && Qwen4ExpDecodeProfile.dumpDirectory == nil && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
    return $standalonePromptScope.withValue(ok, operation: body)
  }

  private struct State {
    var stream: StreamOrDevice = .default
    var qL: MLXFast.MLXFastKernel.Launch?
    var maxSDPAKeys = 0
    var sdpaPad = 1
    var oL: MLXFast.MLXFastKernel.Launch?
    var mlpDownL: MLXFast.MLXFastKernel.Launch?
    var mlpUp: QuantizedLinear?
    var mlpOK = false
    var routerRows = 0
    var sGateRows = 0
    var sDownL: MLXFast.MLXFastKernel.Launch?
    var moeGuL: MLXFast.MLXFastKernel.Launch?
    var moeDnL: MLXFast.MLXFastKernel.Launch?
    var moeOK = false
    var finalDownL: MLXFast.MLXFastKernel.Launch?
    var finalUp: QuantizedLinear?
    var finalOK = false
  }

  private static let lock = NSLock()
  nonisolated(unsafe) private static var state = State()

  private static func tail1(_ x: MLXArray) -> MLXArray { x.dim(1) == 1 ? x : x[0..., (x.dim(1) - 1)..., 0...] }
  private static func padRows(_ x1: MLXArray, _ n: Int) -> MLXArray { n <= 1 ? x1 : padded(x1, widths: [0, .init((n - 1, 0)), 0]) }
  private static func rnd(_ sh: [Int], _ s: UInt64, _ m: Float = 0.8) -> MLXArray {
    (MLXRandom.normal(sh, key: MLXRandom.key(s)) * m).asType(.bfloat16)
  }
  private static func evalSame(_ a: MLXArray, _ b: MLXArray) throws -> Bool {
    CBv2DeferredHostFill.resolveBeforeEvaluation(); try checkedEval(a, b)
    return a.shape == b.shape && a.dtype == .bfloat16 && b.dtype == .bfloat16
      && arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
  }

  static var canProjectQ: Bool { isActiveForPromptTail && lock.withLock { state.stream == .default && state.qL != nil } }
  static var canProjectO: Bool { isActiveForPromptTail && lock.withLock { state.stream == .default && state.oL != nil } }
  static var canProjectMLPHC: Bool { isActiveForPromptTail && lock.withLock { state.stream == .default && state.mlpOK } }
  static var canMixFinal: Bool { isActiveForPromptTail && lock.withLock { state.stream == .default && state.finalOK } }

  static func canAttendCache(_ cache: any CBv2AttendingLayerCache, length l: Int) -> Bool {
    guard isActiveForPromptTail, l >= 256, l % 16 == 0, let p = cache as? PagedLayerCache,
      p.acceptsPromptKVWithoutAttention, p.rows.count == 1, p.kind.attention == .full,
      !p.kind.isBidirectional, !p.qwen4HasWriteFault, p.offset >= 0
    else { return false }
    let mk = lock.withLock { state.stream == .default && state.qL != nil ? state.maxSDPAKeys : 0 }
    return mk > 0 && p.offset + l <= mk
  }

  private static func q8Bank(_ lin: Linear, k: Int, n: Int, gs: Int = 64) -> QuantizedLinear? {
    guard let q = lin as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
      q.mode == .affine, q.bits == 8, q.groupSize == gs, q.bias == nil, q.globalScale == nil, let b = q.biases,
      q.weight.dtype == .uint32, q.weight.shape == [n, k / 4],
      q.scales.dtype == .bfloat16, q.scales.shape == [n, k / gs], b.dtype == .bfloat16, b.shape == q.scales.shape
    else { return nil }
    return q
  }

  private static func makeNax8(k: Int, n: Int, gs: Int, p: Int, nsg: Int) -> MLXFast.MLXFastKernel.Launch {
    let cpt = nsg * 32
    return oneRowNax8Kernel.prepare(
      template: [("T", DType.bfloat16), ("K", k), ("N", n), ("GS", gs), ("P", p), ("NSG", nsg)],
      grid: (32, nsg, (n + cpt - 1) / cpt), threadGroup: (32, nsg, 1),
      outputShapes: [[1, 1, n]], outputDTypes: [.bfloat16])
  }

  private static func run8(
    _ x: MLXArray, _ lin: Linear, k: Int, n: Int, gs: Int = 64, _ l: MLXFast.MLXFastKernel.Launch?
  ) -> MLXArray? {
    guard x.ndim == 3, x.dim(0) == 1, x.dim(2) == k, x.dtype == .bfloat16,
      let l, let q = q8Bank(lin, k: k, n: n, gs: gs), let b = q.biases
    else { return nil }
    return l([tail1(x), q.weight, q.scales, b]).first
  }

  static func projectQ(_ x: MLXArray, _ qProj: Linear) -> MLXArray? {
    isActiveForPromptTail && x.dim(1) > 1
      ? run8(x, qProj, k: 2048, n: 8192, lock.withLock { state.stream == .default ? state.qL : nil }) : nil
  }

  static func projectO(_ gated: MLXArray, _ oProj: Linear) -> MLXArray? {
    canProjectO && gated.dim(1) >= 1
      ? run8(gated, oProj, k: 4096, n: 2048, lock.withLock { state.stream == .default ? state.oL : nil }) : nil
  }

  static func prepareQK(
    q1: MLXArray, kFull: MLXArray, qWeight: MLXArray, kWeight: MLXArray,
    eps: Float, offsets: MLXArray, rotaryDim: Int, base: Float
  ) -> (queries: MLXArray, keys: MLXArray)? {
    let l = kFull.dim(1)
    guard q1.shape == [1, 1, 16, 256], kFull.shape == [1, l, 2, 256],
      q1.dtype == .bfloat16, kFull.dtype == .bfloat16,
      qWeight.shape == [256], kWeight.shape == [256], rotaryDim == 64,
      offsets.ndim == 1, offsets.dim(0) == 1, [.int32, .int64, .uint32].contains(offsets.dtype)
    else { return nil }
    let out = qk1RowKernel(
      [q1, kFull, qWeight, kWeight, Qwen4ExpRMSNormKernel.cachedScalar(eps), offsets,
       Qwen4ExpRMSNormKernel.cachedScalar(log2(base))],
      template: [("T", DType.bfloat16), ("KL", l)],
      grid: (32, 1, 16 + 2 * l), threadGroup: (32, 1, 1),
      outputShapes: [[1, 16, 1, 256], [1, 2, l, 256]], outputDTypes: [.bfloat16, .bfloat16])
    return out.count == 2 ? (out[0], out[1]) : nil
  }

  static func attendDenseLastRow(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
    paged: PagedLayerCache, fusedGate: MLXArray?, dtype: DType
  ) -> (output: MLXArray, gated: Bool)? {
    let l = keys.dim(2)
    guard canAttendCache(paged, length: l), queries.shape == [1, 16, 1, 256], queries.dtype == .bfloat16,
      keys.ndim == 4, keys.dim(0) == 1, keys.dim(1) == 2, keys.dim(3) == 256,
      values.shape == keys.shape, keys.dtype == .bfloat16, values.dtype == .bfloat16
    else { return nil }
    let (mk, padQ) = lock.withLock { (state.maxSDPAKeys, state.sdpaPad) }
    let views = paged.updateKVAndAdvanceOffsets(keys: keys, values: values)
    guard views.count == 1, !paged.qwen4HasWriteFault else { return nil }
    let kA = views[0].keys.dtype == .bfloat16 ? views[0].keys : views[0].keys.asType(.bfloat16)
    let vA = views[0].values.dtype == .bfloat16 ? views[0].values : views[0].values.asType(.bfloat16)
    guard kA.dim(2) >= l, kA.dim(2) <= mk,
      let att = runOneRowSDPA(q1: queries, keys: kA, values: vA, scale: scale, qPad: padQ)
    else { return nil }
    if let fusedGate, Qwen4ExpDenseIndexKeyOnly.prefillStridedGateEnabled,
      att.dtype == fusedGate.dtype, fusedGate.dtype == dtype
    {
      let g1 = fusedGate[0..., (fusedGate.dim(1) - 1)..., 0..., 0...]
      return (Qwen35DecodeFusions.sigmoidGate(att.transposed(0, 2, 1, 3), g1).reshaped(1, 1, 4096), true)
    }
    return (att.transposed(0, 2, 1, 3).reshaped(1, 1, 4096).asType(dtype), false)
  }

  private static func runOneRowSDPA(
    q1: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, qPad: Int
  ) -> MLXArray? {
    let kl = keys.dim(2)
    guard kl > 8, kl <= CBv2Qwen4CausalSoftmax.maxKeys else { return nil }
    let qS = multiply(MLXArray(scale, dtype: .bfloat16), q1)
    if qPad <= 1 {
      let sc = matmul(qS.reshaped(2, 8, 256), keys.reshaped(2, kl, 256).swappedAxes(-1, -2))
      return matmul(softmax(sc, axis: -1, precise: true), values.reshaped(2, kl, 256)).reshaped(1, 16, 1, 256)
    }
    let qP = padded(qS.reshaped(1, 2, 8, 1, 256), widths: [0, 0, 0, .init((qPad - 1, 0)), 0])
    let kE = keys.expandedDimensions(axis: 2), vE = values.expandedDimensions(axis: 2)
    let sc = matmul(qP, kE.swappedAxes(-1, -2))
    let pr = padded(softmax(sc[0..., 0..., 0..., (qPad - 1)..., 0...], axis: -1, precise: true),
                    widths: [0, 0, 0, .init((qPad - 1, 0)), 0])
    return matmul(pr, vE)[0..., 0..., 0..., (qPad - 1)..., 0...].reshaped(1, 16, 1, 256)
  }

  static func projectMLPHC(
    _ m: Qwen4ExpGatedResidual, branch: MLXArray, hyper: MLXArray, inject: MLXArray,
    first: (branch: MLXArray, injection: MLXArray)?
  ) -> (MLXArray, MLXArray, MLXArray)? {
    guard canProjectMLPHC else { return nil }
    let (dl, up) = lock.withLock { (state.mlpDownL, state.mlpUp) }
    return runMLPHC(m, branch: branch, hyper: hyper, inject: inject, first: first, downL: dl, upBank: up)
  }

  private static func runMLPHC(
    _ m: Qwen4ExpGatedResidual, branch: MLXArray, hyper: MLXArray, inject: MLXArray,
    first: (branch: MLXArray, injection: MLXArray)?,
    downL: MLXFast.MLXFastKernel.Launch?, upBank: QuantizedLinear?
  ) -> (MLXArray, MLXArray, MLXArray)? {
    guard m.useCombine, m.hcCount == 4, m.hiddenSize == 2048, m.hcLowrank == 256,
      let downL, let upBank,
      let inj = m.blockInjectWeight.flatMap({ q8Bank($0, k: 8192, n: 4) }), let ib = inj.biases
    else { return nil }
    let b1 = tail1(branch), h1 = tail1(hyper), i1 = tail1(inject)
    let baseH = first.map { f in
      Qwen4ExpFusions.isEnabled
        ? Qwen4ExpFusions.hyperInjection(branch: tail1(f.branch), hyper: h1, injection: tail1(f.injection))
        : Qwen4ExpGatedResidual.hyperInjectionGraph(branch: tail1(f.branch), hyper: h1, injection: tail1(f.injection))
    } ?? h1
    let (hidden, normed) = Qwen4ExpHCFused.normalize(
      .init(hidden: 2048, hcCount: 4), hyper: baseH, pending: (b1, i1), norm: m.hcNorm)
    guard let downRaw = run8(normed, m.inputMixWeightDown, k: 8192, n: 256, downL),
      let ir = CBv2Qwen4HCInjectDirect.launch(
        x: normed.reshaped([1, 8192]), weight: inj.weight, scales: inj.scales, biases: ib,
        partitions: CBv2Qwen4HCInjectDirect.partitions(rows: 320, inputs: 8192))?.reshaped([1, 1, 4])
    else { return nil }
    let (mixed, outInj) = Qwen4ExpHCPrefillNax.upTail(
      Qwen4ExpHCPrefillNax.scaledSilu(downRaw, hcCount: 4), up: upBank, normed: normed, injectRaw: ir, hidden: 2048)
    return (hidden, mixed, outInj)
  }

  static func mixFinal(_ mixer: Qwen4ExpGatedResidual, _ residual: MLXArray) -> MLXArray? {
    guard isActiveForPromptTail else { return nil }
    let cfg = lock.withLock { state }
    guard cfg.stream == .default, cfg.finalOK,
      let out1 = runFinal1(mixer, residual, downL: cfg.finalDownL, upBank: cfg.finalUp)
    else { return nil }
    return broadcast(out1, to: [1, Qwen4ExpPromptTailHead.rows + 1, 2048])
  }

  private static func runFinal1(
    _ m: Qwen4ExpGatedResidual, _ residual: MLXArray,
    downL: MLXFast.MLXFastKernel.Launch?, upBank: QuantizedLinear?
  ) -> MLXArray? {
    guard !m.useCombine, m.hcCount == 4, m.hiddenSize == 2048, m.hcLowrank == 256,
      residual.ndim == 3, residual.dim(0) == 1, residual.dim(2) == 8192, residual.dtype == .bfloat16,
      let downL, let upBank
    else { return nil }
    let (_, normed) = Qwen4ExpHCFused.normalize(
      .init(hidden: 2048, hcCount: 4), hyper: tail1(residual), pending: nil, norm: m.hcNorm)
    guard let downRaw = run8(normed, m.inputMixWeightDown, k: 8192, n: 256, downL) else { return nil }
    return Qwen4ExpHCPrefillNax.upTail(
      Qwen4ExpHCPrefillNax.scaledSilu(downRaw, hcCount: 4), up: upBank, normed: normed, injectRaw: nil, hidden: 2048).0
  }

  static func projectMoE(_ block: Qwen35SparseMoeBlock, _ x: MLXArray) -> MLXArray? {
    guard isActiveForPromptTail else { return nil }
    let cfg = lock.withLock { state }
    return cfg.stream == .default && cfg.moeOK ? runOneRowMoE(block, x, cfg: cfg) : nil
  }

  private static func runOneRowMoE(_ block: Qwen35SparseMoeBlock, _ x: MLXArray, cfg: State) -> MLXArray? {
    guard x.ndim == 3, x.dim(0) == 1, x.dim(1) >= 1, x.dim(2) == 2048, x.dtype == .bfloat16,
      cfg.routerRows > 0, cfg.sGateRows > 0,
      let sg = q8Bank(block.sharedExpert.gateProj, k: 2048, n: 512, gs: 128), let sgb = sg.biases,
      let su = q8Bank(block.sharedExpert.upProj, k: 2048, n: 512, gs: 128), let sub = su.biases,
      let guL = cfg.moeGuL, let dnL = cfg.moeDnL,
      let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([1, 8], dtype: .uint32)),
      banks.gateUp.bits == 4, banks.gateUp.groupSize == 64, banks.down.bits == 4, banks.down.groupSize == 64
    else { return nil }
    let x1 = tail1(x), logits1 = tail1(block.gate(padRows(x1, cfg.routerRows)))
    let route = Qwen4ExpPrefillMoE.routerEnabled
      ? Qwen4ExpPrefillMoE.route(logits: logits1)
      : qwen35A3BRowOwnedRoute(MLX.softmax(logits1, axis: -1, precise: true), rows: 1)
    let ids1 = route.expertIDs.dtype == .uint32 ? route.expertIDs : route.expertIDs.asType(.uint32)
    let scores1 = route.routeScores.asType(.bfloat16)
    guard let sAct = CBv2Qwen4SharedGateUp.launch(
      x: x1.reshaped([1, 2048]), gate: (sg.weight, sg.scales, sgb), up: (su.weight, su.scales, sub),
      groupSize: 128, partitions: CBv2Qwen4SharedGateUp.partitions(rows: 320, outputs: 512, inputs: 2048, groupSize: 128),
      tileRows: 32)?.reshaped([1, 1, 512]),
      let sharedY = run8(sAct, block.sharedExpert.downProj, k: 512, n: 2048, gs: 128, cfg.sDownL),
      let rAct = guL([x1, banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases, ids1]).first,
      let rDn = dnL([rAct, banks.down.weight, banks.down.scales, banks.down.biases, ids1]).first
    else { return nil }
    let sGate = tail1(Qwen4ExpAffineQMM.apply(block.sharedExpertGate, padRows(x1, cfg.sGateRows)))
    return moeCombine1RowKernel(
      [rDn, scores1, sGate, sharedY], template: [("T", DType.bfloat16)],
      grid: (2048, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [[1, 1, 2048]], outputDTypes: [.bfloat16]).first
  }

  private static func verify8(
    _ lin: Linear, rows: Int, k: Int, n: Int, gs: Int = 64, p: Int, nsg: Int, seed: UInt64, tile: Bool? = nil
  ) -> MLXFast.MLXFastKernel.Launch? {
    guard q8Bank(lin, k: k, n: n, gs: gs) != nil else { return nil }
    let l = makeNax8(k: k, n: n, gs: gs, p: p, nsg: nsg)
    let ok = (try? withError { err -> Bool in
      for s in 0 ..< 3 {
        let x = rnd([1, rows, k], seed + UInt64(s))
        guard let got = run8(x, lin, k: k, n: n, gs: gs, l) else { return false }
        try err.check()
        if !(try evalSame(tail1(Qwen4ExpAffineQMM.apply(lin, x, tile: tile)), got)) { return false }
      }
      return true
    }) ?? false
    return ok ? l : nil
  }

  static func prepare(layer: Qwen4ExpDecoderLayer?, finalMixer: Qwen4ExpGatedResidual) {
    lock.withLock { state = State() }
    guard enabled, Device.defaultDevice().deviceType == .gpu, Qwen4ExpHCPrefillNax.available,
      Qwen4ExpPromptTailHead.enabledInProcess, Qwen4ExpLastLayerTail.enabledInProcess,
      let layer, !layer.isLinear, !layer.hasPLE, let attn = layer.selfAttn,
      attn.attentionHeads == 16, attn.kvHeads == 2, attn.headDim == 256
    else { return }
    let t0 = DispatchTime.now().uptimeNanoseconds
    var next = State(stream: .default)
    next.qL = verify8(attn.qProj, rows: 128, k: 2048, n: 8192, p: 1, nsg: 4, seed: 0x9100)
    next.oL = verify8(attn.oProj, rows: 320, k: 4096, n: 2048, p: 1, nsg: 4, seed: 0x9300,
                      tile: attn.tileOutProjection ? true : nil)

    if next.qL != nil {
      for qPad in [1, 64] {
        var mk = 0
        _ = try? withError { err in
          for (idx, kl) in [384, 512, 1024, 1536, 2048].enumerated() {
            let l = min(kl, 512), b = UInt64(0x9200 + idx * 8), off = MLXArray([Int32(kl - l)])
            let qW = rnd([1, l, 16, 512], b), qR = qW.split(parts: 2, axis: -1)[0]
            let kR = rnd([1, l, 2, 256], b + 1), vA = rnd([1, 2, kl, 256], b + 2)
            guard let full = Qwen4ExpQSAQKKernel.apply(
              q: qR, k: kR, qWeight: attn.qNorm.weight, kWeight: attn.kNorm.weight,
              eps: attn.qNorm.eps, offsets: off, rotaryDim: attn.ropeDims, base: attn.ropeBase),
              let oneQK = prepareQK(
                q1: qW[0..., (l - 1)..., 0..., 0...].split(parts: 2, axis: -1)[0], kFull: kR,
                qWeight: attn.qNorm.weight, kWeight: attn.kNorm.weight,
                eps: attn.qNorm.eps, offsets: off, rotaryDim: attn.ropeDims, base: attn.ropeBase)
            else { break }
            let kA = kl == l ? oneQK.keys : concatenated([rnd([1, 2, kl - l, 256], b + 3), oneQK.keys], axis: 2)
            let kRef = kl == l ? full.keys : concatenated([kA[0..., 0..., 0 ..< (kl - l), 0...], full.keys], axis: 2)
            guard let ref = CBv2Qwen4CausalSoftmax.attend(
              queries: full.queries[0..., 0..., (l - 128)..., 0...], keys: kRef, values: vA, scale: attn.scale),
              let got = runOneRowSDPA(q1: oneQK.queries, keys: kA, values: vA, scale: attn.scale, qPad: qPad)
            else { break }
            try err.check()
            guard try evalSame(full.queries[0..., 0..., (l - 1)..., 0...], oneQK.queries),
              try evalSame(full.keys, oneQK.keys), try evalSame(ref[0..., 0..., 127..., 0...], got)
            else { break }
            if idx == 1 { mk = 512 } else if idx > 1 && mk >= 512 { mk = kl }
          }
        }
        if mk > 0 { next.maxSDPAKeys = mk; next.sdpaPad = qPad; break }
      }
    }

    let mlpHC = layer.mlpHyperConnection
    if let up = Qwen4ExpHCPrefillNax.bank(mlpHC.inputMixWeightUp, tokens: 64, rows: 256, hidden: 2048, hcCount: 4),
      q8Bank(mlpHC.inputMixWeightDown, k: 8192, n: 256) != nil,
      mlpHC.blockInjectWeight.flatMap({ q8Bank($0, k: 8192, n: 4) }) != nil
    {
      let dl = makeNax8(k: 8192, n: 256, gs: 64, p: 4, nsg: 1)
      next.mlpOK = (try? withError { err -> Bool in
        for s in 0 ..< 3 {
          let b = UInt64(0x9400 + s * 8)
          let hy = rnd([1, 320, 8192], b, 0.5), br = rnd([1, 320, 2048], b + 1, 0.5)
          let ij = (sigmoid(rnd([1, 320, 4], b + 2, 1.0)) * 2).asType(.bfloat16)
          guard let r1 = mlpHC.projectPrefill(hy, pending: (br, ij)),
            let g1 = runMLPHC(mlpHC, branch: br, hyper: hy, inject: ij, first: nil, downL: dl, upBank: up)
          else { return false }
          try err.check()
          guard try evalSame(tail1(r1.0), g1.0), try evalSame(tail1(r1.1), g1.1), try evalSame(tail1(r1.2), g1.2) else { return false }
          if mlpHC.canPrefillDoubleInject(hy) {
            let fb = rnd([1, 320, 2048], b + 3, 0.5), fi = (sigmoid(rnd([1, 320, 4], b + 4, 1.0)) * 2).asType(.bfloat16)
            guard let r2 = mlpHC.injectTwoThenProject(
              firstBranch: fb, firstInjection: fi, secondBranch: br, secondInjection: ij, hyper: hy),
              let g2 = runMLPHC(mlpHC, branch: br, hyper: hy, inject: ij, first: (fb, fi), downL: dl, upBank: up)
            else { return false }
            try err.check()
            guard try evalSame(tail1(r2.0), g2.0), try evalSame(tail1(r2.1), g2.1), try evalSame(tail1(r2.2), g2.2) else { return false }
          }
        }
        return true
      }) ?? false
      if next.mlpOK { next.mlpDownL = dl; next.mlpUp = up }
    }

    for p in [1, 2, 4] {
      if let l = verify8(layer.mlp.sharedExpert.downProj, rows: 320, k: 512, n: 2048, gs: 128, p: p, nsg: 4, seed: 0x9520) {
        next.sDownL = l; break
      }
    }
    _ = try? withError { err in
      let x512 = rnd([1, 512, 2048], 0x9500, 0.7), x320 = x512[0..., 192..., 0...], x1 = tail1(x512)
      let r512 = tail1(layer.mlp.gate(x512)), r320 = tail1(layer.mlp.gate(x320))
      let g512 = tail1(Qwen4ExpAffineQMM.apply(layer.mlp.sharedExpertGate, x512))
      let g320 = tail1(Qwen4ExpAffineQMM.apply(layer.mlp.sharedExpertGate, x320))
      for r in [1, 64, 128, 320] {
        let c = tail1(layer.mlp.gate(padRows(x1, r)))
        if try evalSame(r320, c), try evalSame(r512, c) { next.routerRows = r; break }
      }
      for r in [1, 64, 128, 320] {
        let c = tail1(Qwen4ExpAffineQMM.apply(layer.mlp.sharedExpertGate, padRows(x1, r)))
        if try evalSame(g320, c), try evalSame(g512, c) { next.sGateRows = r; break }
      }
      try err.check()
    }
    if next.routerRows > 0, next.sGateRows > 0, next.sDownL != nil {
      for k in [oneRowMoEKernel, oneRowMoESafeKernel] {
        var cand = next
        cand.moeGuL = k.prepare(
          template: [("T", DType.bfloat16), ("EPI", true), ("N_C", 1024), ("K_C", 2048), ("BN", 64)],
          grid: (32, 2, 16 * 8), threadGroup: (32, 2, 1), outputShapes: [[8, 512]], outputDTypes: [.bfloat16])
        cand.moeDnL = k.prepare(
          template: [("T", DType.bfloat16), ("EPI", false), ("N_C", 2048), ("K_C", 512), ("BN", 64)],
          grid: (32, 2, 32 * 8), threadGroup: (32, 2, 1), outputShapes: [[8, 2048]], outputDTypes: [.bfloat16])
        let ok = (try? withError { err -> Bool in
          for w in [512, 320] {
            for s in 0 ..< 3 {
              let x = rnd([1, w, 2048], UInt64(0x9600 + w + s), 0.7)
              let ref = tail1(layer.routedMLP(x, tailRows: Qwen4ExpLastLayerTail.tailRows,
                                              replicateLastRow: Qwen4ExpLastLayerTail.oneRowMoEVerified))
              guard let got = runOneRowMoE(layer.mlp, x, cfg: cand) else { return false }
              try err.check()
              if !(try evalSame(ref, got)) { return false }
            }
          }
          return true
        }) ?? false
        if ok { next = cand; next.moeOK = true; break }
      }
    }

    if let fUp = Qwen4ExpHCPrefillNax.bank(finalMixer.inputMixWeightUp, tokens: 64, rows: 256, hidden: 2048, hcCount: 4),
      q8Bank(finalMixer.inputMixWeightDown, k: 8192, n: 256) != nil
    {
      for p in [4, 8, 2, 1, 16] {
        let dl = makeNax8(k: 8192, n: 256, gs: 64, p: p, nsg: 1)
        let ok = (try? withError { err -> Bool in
          for s in 0 ..< 3 {
            let b = UInt64(0x9700 + s * 4)
            let br = rnd([1, 128, 2048], b, 0.6), hy = rnd([1, 128, 8192], b + 1, 0.6)
            let ij = (sigmoid(rnd([1, 128, 4], b + 2, 1.0)) * 2).asType(.bfloat16)
            let h128 = layer.materialize(.pending(branch: br, hyper: hy, injection: ij))
            let ref = tail1(finalMixer.mix(h128))
            guard let got = runFinal1(finalMixer, tail1(h128), downL: dl, upBank: fUp) else { return false }
            try err.check()
            if !(try evalSame(ref, got)) { return false }
          }
          return true
        }) ?? false
        if ok { next.finalDownL = dl; next.finalUp = fUp; next.finalOK = true; break }
      }
    }

    lock.withLock { state = next }
    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    let msg = "[qwen4-last-layer-1row] q=\(next.qL != nil) sdpa=\(next.maxSDPAKeys)(pad=\(next.sdpaPad)) "
      + "o=\(next.oL != nil) mlp_hc=\(next.mlpOK) moe=\(next.moeOK)(r=\(next.routerRows),g=\(next.sGateRows),sd=\(next.sDownL != nil)) "
      + "final_hc=\(next.finalOK), \(String(format: "%.0f", ms)) ms\n"
    FileHandle.standardError.write(Data(msg.utf8))
  }

  private static let qk1RowKernel = MLXFast.metalKernel(
    name: "qwen4_last_layer_1row_qk_norm_rope",
    inputNames: ["xq", "xk", "wq", "wk", "eps", "offs", "log_base"], outputNames: ["yq", "yk"],
    source: #"""
const uint lane = thread_index_in_simdgroup, z = threadgroup_position_in_grid.z, L = uint(KL);
const bool is_q = z < 16u;
const uint h = is_q ? z : ((z - 16u) / L), l = is_q ? (L - 1u) : ((z - 16u) % L);
const device T* wr = is_q ? wq : wk;
const int64_t ws = is_q ? wq_strides[0] : wk_strides[0], st = is_q ? xq_strides[3] : xk_strides[3];
const device T* xr = is_q ? (xq + int64_t(h) * xq_strides[2]) : (xk + int64_t(l) * xk_strides[1] + int64_t(h) * xk_strides[2]);
vec<T, 4> w0, w1, x0, x1;
for (int i = 0; i < 4; ++i) {
  w0[i] = wr[(int(lane) * 4 + i) * ws]; w1[i] = wr[(128 + int(lane) * 4 + i) * ws];
  x0[i] = xr[(int(lane) * 4 + i) * st]; x1[i] = xr[(128 + int(lane) * 4 + i) * st];
}
const float th = (1.0f * float(int(l) + int(offs[0]))) * metal::precise::exp2(-(float(int(lane)) / 32.0f) * log_base[0]);
const float cs = metal::fast::cos(th), sn = metal::fast::sin(th), ev = eps[0];
float tot = 0.0f;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  for (int i = 0; i < 4; ++i) { const float v = float(x0[i]); tot = (v * v) + tot; }
  for (int i = 0; i < 4; ++i) { const float v = float(x1[i]); tot = (v * v) + tot; }
  tot = 0.0f + tot;
}
tot = simd_sum(tot);
vec<T, 4> nv0, nv1;
{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  const float inv = metal::precise::rsqrt(tot * (1.0f / 256.0f) + ev);
  for (int i = 0; i < 4; ++i) {
    nv0[i] = T((float(x0[i]) * inv) * (1.0f + float(w0[i])));
    nv1[i] = T((float(x1[i]) * inv) * (1.0f + float(w1[i])));
  }
}
device T* out = is_q ? (yq + size_t(h) * 256u) : (yk + size_t(h * L + l) * 256u);
*(device vec<T, 4>*)(out + 128 + int(lane) * 4) = nv1;
if (lane >= 16u) *(device vec<T, 4>*)(out + int(lane) * 4) = nv0;
const uint2 pk = as_type<uint2>(nv0);
const uint el = lane & 3u;
const float r1 = float(as_type<vec<T, 4>>(simd_shuffle(pk, ushort(lane >> 2)))[el]);
const float r2 = float(as_type<vec<T, 4>>(simd_shuffle(pk, ushort(8u + (lane >> 2))))[el]);
out[lane] = T(r1 * cs - r2 * sn);
out[lane + 32u] = T(r1 * sn + r2 * cs);
"""#,
    ensureRowContiguous: false)

  private static let naxHeader =
    MiMoV26NAXMetalSources.mlxHeader + "\nusing namespace metal;\nusing namespace mlx::steel;\n"
    + #"""
#define QWEN4_NAX_SETUP(c_var) \
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate); \
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op; \
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>(); \
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>(); \
  using ct_a_t = metal::remove_addrspace_t<decltype(ct_a)>; \
  using ct_b_t = metal::remove_addrspace_t<decltype(ct_b)>; \
  auto c_var = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>()
#define QWEN4_SHUF_SB(csb, sh, lane) \
  uint4 sh; STEEL_PRAGMA_UNROLL for (short r_ = 0; r_ < 4; r_++) sh[r_] = simd_shuffle(csb, ushort((lane & ~9u) | uint((r_ & 1) + (r_ >> 1) * 8)))
METAL_FUNC uint4 qwen4_1row_tx8(uint4 p, uint lane) {
  const bool h = (lane & 8u) != 0, o = (lane & 1u) != 0;
  const uint a0 = simd_shuffle_xor(h ? p.x : p.z, ushort(8)), a1 = simd_shuffle_xor(h ? p.y : p.w, ushort(8));
  const uint2 lo = h ? uint2(a0, a1) : uint2(p.x, p.y), hi = h ? uint2(p.z, p.w) : uint2(a0, a1);
  const uint b0 = simd_shuffle_xor(o ? lo.x : lo.y, ushort(1)), b1 = simd_shuffle_xor(o ? hi.x : hi.y, ushort(1));
  return o ? uint4(b0, lo.y, b1, hi.y) : uint4(lo.x, b0, hi.x, b1);
}
METAL_FUNC ushort4 qwen4_1row_tx4(uint2 raw, uint lane) {
  const bool h = (lane & 8u) != 0, o = (lane & 1u) != 0;
  const uint ot = simd_shuffle_xor(h ? raw.x : raw.y, ushort(8));
  const ushort2 lo = as_type<ushort2>(h ? ot : raw.x), hi = as_type<ushort2>(h ? raw.y : ot);
  const ushort2 rv = as_type<ushort2>(simd_shuffle_xor(as_type<uint>(o ? ushort2(lo.x, hi.x) : ushort2(lo.y, hi.y)), ushort(1)));
  return o ? ushort4(rv.x, lo.y, rv.y, hi.y) : ushort4(lo.x, rv.x, hi.x, rv.y);
}
struct Qwen4OneRowSig {
  template <typename U> U operator()(U x) thread { auto y = 1 / (1 + metal::precise::exp(metal::abs(x))); return (x < 0) ? y : 1 - y; }
};
"""#

  private static let oneRowNax8Kernel = MLXFast.metalKernel(
    name: "qwen4_last_layer_1row_nax_8bit",
    inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
    source: #"""
threadgroup T xs[K];
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = sg * 32u + lane;
for (uint i = tid; i < uint(K / 4); i += uint(NSG * 32)) ((threadgroup vec<T, 4>*)xs)[i] = ((const device vec<T, 4>*)x)[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
const int col = (int(threadgroup_position_in_grid.z) * NSG + int(sg)) * 32;
if (col >= N) return;
const short2 sc = BaseNAXFrag::get_coord();
constexpr int k_u4 = K / 16, kg = K / GS, spg = GS / 16, kp = k_u4 / P;
const int wr = min(col + int(sc.y) + 2 * int(sc.x), N - 1);
const device uint4* wp = ((const device uint4*)w) + size_t(wr) * size_t(k_u4);
const device T* sp = scales + size_t(wr) * size_t(kg), *bp = biases + size_t(wr) * size_t(kg);
QWEN4_NAX_SETUP(ct_c);
float acc0[4], acc1[4];
STEEL_PRAGMA_NO_UNROLL for (int part = 0; part < P; part++) {
  STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) ct_c[e] = 0.0f;
  STEEL_PRAGMA_NO_UNROLL for (int step = part * kp; step < (part + 1) * kp; step++) {
    const int g = step / spg;
    QWEN4_SHUF_SB(as_type<uint>(vec<T, 2>(sp[g], bp[g])), sh, lane);
    const vec<T, 4> ax = *(const threadgroup vec<T, 4>*)(xs + step * 16 + int(sc.x));
    const uint4 p8 = qwen4_1row_tx8(wp[step], lane);
    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; h++) {
      const vec<T, 2> v0 = as_type<vec<T, 2>>(sh[h]), v1 = as_type<vec<T, 2>>(sh[2 + h]);
      const float sf0 = float(v0[0]), bf0 = float(v0[1]), sf1 = float(v1[0]), bf1 = float(v1[1]);
      const uint q0 = p8[h], q1 = p8[2 + h];
      STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
        ct_b[h * 4 + j] = static_cast<T>(sf0 * float((q0 >> (8 * j)) & 0xffu) + bf0);
        ct_b[8 + h * 4 + j] = static_cast<T>(sf1 * float((q1 >> (8 * j)) & 0xffu) + bf1);
      }
    }
    STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = ax[c]; ct_a[4 + c] = ax[c]; }
    op.run(ct_a, ct_b, ct_c);
  }
  STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {
    if (part == 0) { acc0[j] = ct_c[j]; acc1[j] = ct_c[8 + j]; } else { acc0[j] += ct_c[j]; acc1[j] += ct_c[8 + j]; }
  }
}
if (sc.y == 0) {
  *(device vec<T, 4>*)(y + col + sc.x) = vec<T, 4>(T(acc0[0]), T(acc0[1]), T(acc0[2]), T(acc0[3]));
  *(device vec<T, 4>*)(y + col + 16 + sc.x) = vec<T, 4>(T(acc1[0]), T(acc1[1]), T(acc1[2]), T(acc1[3]));
}
"""#,
    header: naxHeader, ensureRowContiguous: true, mathMode: .safe)

  private static let moeSource = #"""
constexpr int cb_cnt = N_C / BN, K_it = K_C / 64;
const uint z = threadgroup_position_in_grid.z, slot = z / uint(cb_cnt);
const int cb = int(z % uint(cb_cnt));
if (slot >= 8u) return;
const uint sgid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const short2 sc = BaseNAXFrag::get_coord();
const device T* xp = EPI ? x : (x + size_t(slot) * size_t(K_C));
const int row = int(sgid * 32u + uint(sc.y + 2 * sc.x));
const int r = EPI ? ((row / 16) & 1) * (N_C / 2) + cb * (BN / 2) + ((row / 16) >> 1) * 16 + (row & 15) : cb * BN + row;
const size_t wr = size_t(expert_ids[slot]) * size_t(N_C) + size_t(r);
const device uint32_t* src = w + wr * size_t(K_C / 8);
const device T* sp = scales + wr * size_t(K_C / 64), *bp = biases + wr * size_t(K_C / 64);
QWEN4_NAX_SETUP(c0);
STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) c0[e] = 0.0f;
STEEL_PRAGMA_NO_UNROLL for (int kb = 0; kb < K_it; kb++) {
  const device packed_uint4* p = (const device packed_uint4*)(src + kb * 8);
  const uint4 cur0 = uint4(p[0]), cur1 = uint4(p[1]);
  QWEN4_SHUF_SB(as_type<uint>(ushort2(as_type<ushort>(sp[kb]), as_type<ushort>(bp[kb]))), sh, lane);
  for (short h = 0; h < 2; h++) {
    const uint4 w4 = h == 0 ? cur0 : cur1;
    const int k_base = kb * 64 + int(h) * 32;
    STEEL_PRAGMA_NO_UNROLL for (short sub = 0; sub < 2; sub++) {
      const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp + k_base + int(sub) * 16 + int(sc.x));
      const ushort4 packs = qwen4_1row_tx4(sub == 0 ? uint2(w4.x, w4.y) : uint2(w4.z, w4.w), lane);
      STEEL_PRAGMA_UNROLL for (short rr = 0; rr < 4; rr++) {
        const ushort2 u = as_type<ushort2>(sh[rr]);
        const float sr = float(as_type<T>(u.x)), br = float(as_type<T>(u.y));
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++)
          ct_b[(rr / 2) * 8 + (rr & 1) * 4 + j] = static_cast<T>(sr * float((uint(packs[rr]) >> (4 * j)) & 0xfu) + br);
      }
      STEEL_PRAGMA_UNROLL for (short c = 0; c < 4; c++) { ct_a[c] = a0[c]; ct_a[4 + c] = a0[c]; }
      op.run(ct_a, ct_b, c0);
    }
  }
}
if (sc.y == 0) {
  if constexpr (EPI) {
    device T* yb = y + size_t(slot) * size_t(N_C / 2) + cb * (BN / 2) + 16 * int(sgid);
    vec<T, 4> o;
    STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) { const T g = T(c0[j]), u = T(c0[8 + j]); o[j] = (g * Qwen4OneRowSig()(g)) * u; }
    *(device vec<T, 4>*)(yb + sc.x) = o;
  } else {
    device T* yb = y + size_t(slot) * size_t(N_C) + cb * BN + 32 * int(sgid);
    *(device vec<T, 4>*)(yb + sc.x) = vec<T, 4>(T(c0[0]), T(c0[1]), T(c0[2]), T(c0[3]));
    *(device vec<T, 4>*)(yb + 16 + sc.x) = vec<T, 4>(T(c0[8]), T(c0[9]), T(c0[10]), T(c0[11]));
  }
}
"""#

  private static let oneRowMoEKernel = MLXFast.metalKernel(
    name: "qwen4_last_layer_1row_moe_nax4",
    inputNames: ["x", "w", "scales", "biases", "expert_ids"], outputNames: ["y"],
    source: moeSource, header: naxHeader, ensureRowContiguous: true)

  private static let oneRowMoESafeKernel = MLXFast.metalKernel(
    name: "qwen4_last_layer_1row_moe_nax4_safe",
    inputNames: ["x", "w", "scales", "biases", "expert_ids"], outputNames: ["y"],
    source: moeSource, header: naxHeader, ensureRowContiguous: true, mathMode: .safe)

  private static let moeCombine1RowKernel = MLXFast.metalKernel(
    name: "qwen4_last_layer_1row_moe_combine",
    inputNames: ["routed", "weights", "gate", "shared"], outputNames: ["output"],
    source: #"""
const uint f = thread_position_in_grid.x;
if (f >= 2048u) return;
T acc = T(0);
for (uint slot = 0u; slot < 8u; ++slot) acc = acc + T(float(routed[slot * 2048u + f]) * float(weights[slot]));
output[f] = acc + Qwen4OneRowSig()(gate[0]) * shared[f];
"""#,
    header: naxHeader, ensureRowContiguous: true)
}
