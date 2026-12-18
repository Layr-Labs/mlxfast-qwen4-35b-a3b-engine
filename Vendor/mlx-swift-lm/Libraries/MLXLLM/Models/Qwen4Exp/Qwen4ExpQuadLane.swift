// Copyright © 2026 Eigen Labs. Zero-fallback W=16 copy lockstep (DARKBLOOM_QWEN4_QUAD16).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpQuadLane {
 typealias Res = Qwen4ExpDecoderLayer.Residual
 typealias Mix = (MLXArray, MLXArray, MLXArray)
 typealias Eval = CBv2RecurrentStateEvaluation

 static var enabled: Bool { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_QUAD16") }
 static var minimumMatch: Int {
  guard let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QUAD16_MIN_MATCH"]?
   .trimmingCharacters(in: .whitespacesAndNewlines), let v = Int(r), v >= 4
  else { return 16 }
  return v
 }
 private static var logEnabled: Bool {
  if let r = getenv("DARKBLOOM_QWEN4_QUAD16_LOG") { return String(cString: r) == "1" }
  return Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QUAD16_LOG"] == "1"
 }
 private static func logAbort(_ s: String, _ i: Int, _ p: Int) {
  if logEnabled { FileHandle.standardError.write(Data("[qwen4-quad16] abort stage=\(s) layer=\(i) pos=\(p)\n".utf8)) }
 }

 private static let lock = NSLock()
 nonisolated(unsafe) private static var verifiedFlag = false
 nonisolated(unsafe) private static var leadMatchLength = 0

 static var verified: Bool { lock.withLock { verifiedFlag } }
 static func noteLeadMatch(_ n: Int) { lock.withLock { leadMatchLength = n } }
 static func clearLeadMatch() { lock.withLock { leadMatchLength = 0 } }
 private static func consumeLeadMatch() -> Int {
  lock.withLock { defer { leadMatchLength = 0 }; return leadMatchLength }
 }

 let scope: CBv2MTPCopyPrefixScope.Adjacent?
 let depth: Int, positionB: Int
 let tokensB: [Int], tokensC: [Int], tokensD: [Int]
 let idsB: MLXArray, idsC: MLXArray, idsD: MLXArray
 let stateB: Eval, stateC: Eval, stateD: Eval
 let indices: [Int]
 var resB: Res, resC: Res, resD: Res
 var viewsB = [PagedLayerCache](), viewsC = [PagedLayerCache](), viewsD = [PagedLayerCache]()
 var allViews = [PagedLayerCache]()
 var alive = true, completed = 0

 private init(
  scope: CBv2MTPCopyPrefixScope.Adjacent?, depth: Int, positionB: Int,
  tokensB: [Int], tokensC: [Int], tokensD: [Int],
  idsB: MLXArray, idsC: MLXArray, idsD: MLXArray,
  stateB: Eval, stateC: Eval, stateD: Eval, indices: [Int],
  resB: Res, resC: Res, resD: Res
 ) {
  self.scope = scope; self.depth = depth; self.positionB = positionB
  self.tokensB = tokensB; self.tokensC = tokensC; self.tokensD = tokensD
  self.idsB = idsB; self.idsC = idsC; self.idsD = idsD
  self.stateB = stateB; self.stateC = stateC; self.stateD = stateD
  self.indices = indices; self.resB = resB; self.resC = resC; self.resD = resD
  scope?.started = true
 }

 static func make(
  owner: Qwen4ExpTextModelInner, scope: CBv2MTPCopyPrefixScope.Adjacent,
  tokensB: [Int], tokensC: [Int], tokensD: [Int], positionB: Int,
  first: Eval, caches: [any CBv2AttendingLayerCache]
 ) -> Qwen4ExpQuadLane? {
  let matchLen = consumeLeadMatch(), depth = owner.layers.count, vocab = owner.configuration.vocabularySize
  guard enabled, verified, matchLen >= minimumMatch, depth > 0, !scope.started,
   Qwen4ExpCopyPrefix.enabledByEnvironment,
   !Qwen4ExpCopyPrefix.checkEnabled, !Qwen4ExpCopyPrefix.leadCheckEnabled,
   owner.configuration.modelType.hasPrefix("qwen4_moe"),
   Device.defaultDevice().deviceType == .gpu, CBv2DeferredHostFill.current == nil,
   Qwen4ExpVerifyTile8.window?.pairedInput != nil, Qwen4ExpVerifyTile8.window?.pairedOutput != nil,
   Qwen4ExpGDNDeferred.active(positions: 4), Qwen4ExpGDNDeferred.pairVerified,
   Qwen4ExpStageRepeat.spec == nil,
   !Qwen4ExpDecodeProfile.evaluatingHooksArmed, !Qwen4ExpDecodeProfile.coarseEnabled(),
   Qwen4ExpDecodeProfile.dumpDirectory == nil, Qwen4ExpDecodeProfile.dumpStagesPosition == nil,
   tokensB.count == 4, tokensC.count == 4, tokensD.count == 4,
   (tokensB + tokensC + tokensD).allSatisfy({ (0 ..< vocab).contains($0) }),
   owner.layers.filter({ $0.hasPLE }).count <= 1,
   let last = owner.layers.last, !last.isLinear, !last.hasPLE, last.ple == nil
  else { return nil }

  var attnIdx = 0
  for i in 0 ..< depth {
   let l = owner.layers[i]
   if l.isLinear {
    guard l.linearAttn != nil, l.hasPLE == (l.ple != nil) else { return nil }
   } else {
    guard !l.hasPLE, l.ple == nil, attnIdx < caches.count,
     let c = caches[attnIdx] as? PagedLayerCache,
     c.kind.modelLayerIndex == nil || c.kind.modelLayerIndex == i,
     !c.qwen4HasWriteFault, c.offset == positionB - 4, let a = l.selfAttn,
     c.offset + 16 <= min(1023, a.indexer.tokenBudget),
     a.supportsAheadWindow(offset: positionB, length: 4),
     a.supportsAheadWindow(offset: positionB + 4, length: 4),
     a.supportsAheadWindow(offset: positionB + 8, length: 4)
    else { return nil }
    attnIdx += 1
   }
  }
  let idx = owner.copyPrefixStateIndices(Array(0 ..< depth))
  let rB = tokensB.compactMap(Int32.init(exactly:)), rC = tokensC.compactMap(Int32.init(exactly:))
  let rD = tokensD.compactMap(Int32.init(exactly:))
  guard attnIdx == caches.count, !idx.isEmpty, rB.count == 4, rC.count == 4, rD.count == 4,
   let sB = first.makeAdjacentEvaluation(idx),
   let sC = Eval.detachedChain(idx), let sD = Eval.detachedChain(idx)
  else { return nil }
  let aB = MLXArray(rB).reshaped([1, 4]), aC = MLXArray(rC).reshaped([1, 4]), aD = MLXArray(rD).reshaped([1, 4])
  return Qwen4ExpQuadLane(
   scope: scope, depth: depth, positionB: positionB, tokensB: tokensB, tokensC: tokensC, tokensD: tokensD,
   idsB: aB, idsC: aC, idsD: aD, stateB: sB, stateC: sC, stateD: sD, indices: idx,
   resB: .hidden(owner.embedAndTile(aB)), resC: .hidden(owner.embedAndTile(aC)), resD: .hidden(owner.embedAndTile(aD)))
 }

 private static func seed(_ idx: Int, into dst: Eval, from src: Eval) -> Bool {
  dst.seedAdjacent(idx, from: src) || dst.seedFromDetached(idx, from: src)
 }
 private static func windowBuilt(_ v: PagedLayerCache) -> Bool {
  guard let w = v.aheadWindow else { return false }
  return w.isComplete && !w.failed && w.indexWindow != nil && !v.qwen4HasWriteFault
 }
 private func submitSolo(_ outA: Res, _ sub: Qwen4ExpLayerSubmission.Plan?) -> Res {
  if let sub, case .pending(let b, _, _) = outA { Qwen4ExpDecodeProfile.timed("submit") { sub.submit(b) } }
  return outA
 }
 private func abortAfterBranchA(
  _ layer: Qwen4ExpDecoderLayer, _ i: Int, _ idsA: MLXArray, _ stateA: Eval,
  _ mixA: Mix, _ branchA: MLXArray, _ sub: Qwen4ExpLayerSubmission.Plan?
 ) -> Res {
  alive = false
  return submitSolo(
   layer.cbv2ForwardDeferred(
    .hidden(mixA.0), inputIds: idsA, modelLayerIndex: i, attentionCache: nil,
    recurrentState: [stateA], positionIds: nil, captureRecurrentWindow: true,
    preparedInput: .init(mixer: mixA, projection: nil), attentionBranch: branchA),
   sub)
 }

 func stepLayer(
  _ layer: Qwen4ExpDecoderLayer, at i: Int, currentA: Res, idsA: MLXArray, stateA: Eval,
  attentionCache: (any CBv2AttendingLayerCache)?,
  submitFirstMixer: ((MLXArray) -> Void)?,
  layerSubmission: Qwen4ExpLayerSubmission.Plan?
 ) -> Res {
  func fallbackFull(
   _ pleA: MLXArray? = nil, _ prep: Qwen4ExpDecoderLayer.PreparedInput? = nil,
   _ cache: (any CBv2AttendingLayerCache)? = attentionCache
  ) -> Res {
   alive = false
   return submitSolo(
    layer.cbv2ForwardDeferred(
     currentA, inputIds: idsA, modelLayerIndex: i, attentionCache: cache,
     recurrentState: [stateA], positionIds: nil, captureRecurrentWindow: true,
     submitFirstMixer: submitFirstMixer, preparedInput: prep, pleHidden: pleA),
    layerSubmission)
  }
  guard alive, i == completed else { return fallbackFull() }
  let attnHC = layer.attnHyperConnection
  func plainMix(_ r: Res) -> Mix {
   let o = attnHC(Qwen4ExpActivation.keep(layer.materialize(r))); return (o.1, o.0, o.2)
  }

  let mixA: Mix, mixB: Mix, mixC: Mix, mixD: Mix
  if !layer.hasPLE, layer.ple == nil,
   case .pending(let ab, let ah, let ai) = currentA, case .pending(let bb, let bh, let bi) = resB,
   case .pending(let cb, let ch, let ci) = resC, case .pending(let db, let dh, let di) = resD,
   !attnHC.canPrefillDoubleInject(ah), !attnHC.canPrefillDoubleInject(bh),
   !attnHC.canPrefillDoubleInject(ch), !attnHC.canPrefillDoubleInject(dh),
   attnHC.canInjectThenProject(branch: ab, hyper: ah, injection: ai),
   attnHC.canInjectThenProject(branch: bb, hyper: bh, injection: bi),
   attnHC.canInjectThenProject(branch: cb, hyper: ch, injection: ci),
   attnHC.canInjectThenProject(branch: db, hyper: dh, injection: di)
  {
   (mixA, mixB) = Qwen4ExpHCWindow.pairing(hyper: bh, branch: bb, inject: bi) {
    (attnHC.injectThenProject(branch: ab, hyper: ah, injection: ai),
     attnHC.injectThenProject(branch: bb, hyper: bh, injection: bi))
   }
   (mixC, mixD) = Qwen4ExpHCWindow.pairing(hyper: dh, branch: db, inject: di) {
    (attnHC.injectThenProject(branch: cb, hyper: ch, injection: ci),
     attnHC.injectThenProject(branch: db, hyper: dh, injection: di))
   }
  } else if layer.hasPLE, let ple = layer.ple {
   let pleIdx = Qwen4ExpNGramGeometry.recurrentLayerIndex(i)
   func runPLE(_ r: Res, _ ids: MLXArray, _ st: Eval) -> MLXArray {
    ple.cbv2Forward(
     Qwen4ExpActivation.keep(layer.materialize(r)), inputIds: ids, recurrentState: [st],
     captureRecurrentWindow: true, tieState: layer.tiesPrefillStates, addResidual: true, decode: false)
   }
   let hA = runPLE(currentA, idsA, stateA)
   guard Self.seed(pleIdx, into: stateB, from: stateA) else { Self.logAbort("ple-B", i, positionB); return fallbackFull(hA) }
   let hB = runPLE(resB, idsB, stateB)
   guard Self.seed(pleIdx, into: stateC, from: stateB) else { Self.logAbort("ple-C", i, positionB); return fallbackFull(hA) }
   let hC = runPLE(resC, idsC, stateC)
   guard Self.seed(pleIdx, into: stateD, from: stateC) else { Self.logAbort("ple-D", i, positionB); return fallbackFull(hA) }
   let hD = runPLE(resD, idsD, stateD)
   let oA = attnHC(hA), oB = attnHC(hB), oC = attnHC(hC), oD = attnHC(hD)
   mixA = (oA.1, oA.0, oA.2); mixB = (oB.1, oB.0, oB.2); mixC = (oC.1, oC.0, oC.2); mixD = (oD.1, oD.0, oD.2)
  } else {
   mixA = plainMix(currentA); mixB = plainMix(resB); mixC = plainMix(resC); mixD = plainMix(resD)
  }

  let branchA: MLXArray, branchB: MLXArray, branchC: MLXArray, branchD: MLXArray
  if layer.isLinear {
   guard let gdn = layer.linearAttn else { return fallbackFull() }
   typealias Proj = Qwen35GatedDeltaNet.PairedProjection
   guard let ab = gdn.pairedInputs(mixA.1, mixB.1), let cd = gdn.pairedInputs(mixC.1, mixD.1) else {
    Self.logAbort("gdn-proj", i, positionB)
    return fallbackFull(nil, .init(mixer: mixA, projection: nil), nil)
   }
   let (pA, pB, pairAB) = (ab.0, ab.1, ab.both), (pC, pD, pairCD) = (cd.0, cd.1, cd.both)
   func stepOne(_ m: MLXArray, _ p: Proj, _ st: Eval, _ c: Qwen4ExpGDNDeferred.Step?) -> MLXArray? {
    Qwen4ExpGDNVecState.$scope.withValue(layer.vecGDNState) {
     gdn.qwen4DeferredVerify(m, modelLayerIndex: i, recurrentState: [st], projected: p, computed: c, beforeOutput: true)
    }
   }
   let jAB = Qwen4ExpGDNVecState.$scope.withValue(layer.vecGDNState) {
    gdn.qwen4PairStep(pairAB, modelLayerIndex: i, recurrentState: stateA)
   }
   guard let nA = stepOne(mixA.1, pA, stateA, jAB?.first) else {
    Self.logAbort("gdn-A", i, positionB)
    return fallbackFull(nil, .init(mixer: mixA, projection: pA), nil)
   }
   func abortGDN(_ why: String) -> Res {
    Self.logAbort(why, i, positionB)
    let bA = gdn.qwen4VerifyOutput(nA); submitFirstMixer?(bA)
    return abortAfterBranchA(layer, i, idsA, stateA, mixA, bA, layerSubmission)
   }
   guard Self.seed(i, into: stateB, from: stateA), let nB = stepOne(mixB.1, pB, stateB, jAB?.second),
    Self.seed(i, into: stateC, from: stateB)
   else { return abortGDN("gdn-B") }
   let jCD = Qwen4ExpGDNVecState.$scope.withValue(layer.vecGDNState) {
    gdn.qwen4PairStep(pairCD, modelLayerIndex: i, recurrentState: stateC)
   }
   guard let nC = stepOne(mixC.1, pC, stateC, jCD?.first), Self.seed(i, into: stateD, from: stateC),
    let nD = stepOne(mixD.1, pD, stateD, jCD?.second)
   else { return abortGDN("gdn-CD") }

   let jnAB = jAB?.normed.reshaped(1, 8, -1), jnCD = jCD?.normed.reshaped(1, 8, -1)
   let oAB = Qwen4ExpVerifyTile8.pairOutput(gdn.outProj, nA, nB, joined: jnAB, sums: jAB?.normedSums)
    ?? (gdn.qwen4VerifyOutput(nA), gdn.qwen4VerifyOutput(nB))
   let oCD = Qwen4ExpVerifyTile8.pairOutput(gdn.outProj, nC, nD, joined: jnCD, sums: jCD?.normedSums)
    ?? (gdn.qwen4VerifyOutput(nC), gdn.qwen4VerifyOutput(nD))
   (branchA, branchB, branchC, branchD) = (oAB.0, oAB.1, oCD.0, oCD.1)
   submitFirstMixer?(branchA)
  } else {
   guard let attn = layer.selfAttn, let ownerCache = attentionCache as? PagedLayerCache,
    let pAB = attn.pairedProjections(mixA.1, mixB.1), pAB.left.count >= 4, pAB.right.count >= 4,
    let pCD = attn.pairedProjections(mixC.1, mixD.1), pCD.left.count >= 4, pCD.right.count >= 4
   else {
    Self.logAbort("qsa-proj", i, positionB)
    return fallbackFull(nil, .init(mixer: mixA, projection: nil), attentionCache)
   }
   let outA: MLXArray, outB: MLXArray, outC: MLXArray, outD: MLXArray
   func abortQSA(_ why: String, _ aOut: MLXArray) -> Res {
    Self.logAbort(why, i, positionB)
    return abortAfterBranchA(layer, i, idsA, stateA, mixA, attn.verifyOutput(aOut), layerSubmission)
   }
   func attendPair(
    _ p: (left: [MLXArray], right: [MLXArray], joined: [MLXArray]),
    _ m0: MLXArray, _ m1: MLXArray, _ c0: PagedLayerCache, _ secPos: Int, _ lead: Bool
   ) -> (MLXArray, MLXArray?, MLXArray?, MLXArray?, PagedLayerCache?) {
    if let a = attn.pairedAttend8(
     joined: p.joined, left: m0, right: m1, leftRawIndex: p.left[3], rightRawIndex: p.right[3],
     cache: c0, expectedSecondOffset: secPos)
    {
     guard (!lead || Self.windowBuilt(c0)), Self.windowBuilt(a.viewB) else {
      return (a.first, nil, nil, nil, a.viewB)
     }
     return (a.first, a.second, a.joined, a.sums, a.viewB)
    }
    let qk = (Qwen4ExpQSAQKKernel.pairActive && (!lead || Qwen4ExpQSAQKKernel.pairLeadEnabled))
     ? attn.pairedQK(joined: p.joined, cache: c0, expectedSecondOffset: secPos) : nil
    let o0 = attn.cbv2Forward(m0, cache: c0, projected: p.left, preparedQK: qk?.first, beforeOutput: true)
    let c1 = lead
     ? (Self.windowBuilt(c0) ? c0.speculativeWindowViewAfter(width: 4) : nil)
     : ((!c0.qwen4HasWriteFault && c0.offset == secPos) ? c0.speculativeWindowView(width: 4) : nil)
    guard let v1 = c1 else { return (o0, nil, nil, nil, nil) }
    let o1 = attn.cbv2Forward(m1, cache: v1, projected: p.right, preparedQK: qk?.second, beforeOutput: true)
    return Self.windowBuilt(v1) ? (o0, o1, nil, nil, v1) : (o0, nil, nil, nil, v1)
   }
   let rAB = attendPair(pAB, mixA.1, mixB.1, ownerCache, positionB, false)
   outA = rAB.0
   if let vB = rAB.4 { viewsB.append(vB); allViews.append(vB) }
   guard let gotB = rAB.1, let viewB = rAB.4 else { return abortQSA("qsa-AB", outA) }
   outB = gotB
   guard let viewC = viewB.speculativeWindowViewAfter(width: 4) else { return abortQSA("qsa-openC", outA) }
   viewsC.append(viewC); allViews.append(viewC)
   let rCD = attendPair(pCD, mixC.1, mixD.1, viewC, positionB + 8, true)
   outC = rCD.0
   if let vD = rCD.4 { viewsD.append(vD); allViews.append(vD) }
   guard let gotD = rCD.1 else { return abortQSA("qsa-CD", outA) }
   outD = gotD
   let (jAB, sAB, jCD, sCD) = (rAB.2, rAB.3, rCD.2, rCD.3)
   let oAB = attn.pairedOutput(outA, outB, joined: jAB, sums: sAB)
   let oCD = attn.pairedOutput(outC, outD, joined: jCD, sums: sCD)
   (branchA, branchB, branchC, branchD) = (oAB.0, oAB.1, oCD.0, oCD.1)
  }

  let mlpHC = layer.mlpHyperConnection
  let sharedW = [layer.mlp.sharedExpert.gateProj.weight, layer.mlp.sharedExpert.upProj.weight]
  let touch: Qwen4ExpWeightWarm.PairTouch? = Qwen4ExpWeightWarm.PairTouch.enabled ? .init() : nil
  func makeHold(_ b: MLXArray, _ h: MLXArray, _ inj: MLXArray) -> Qwen4ExpHCWindow.MixerHold? {
   guard Qwen4ExpHCWindow.pairsMLP, mlpHC.canInjectThenProject(branch: b, hyper: h, injection: inj) else { return nil }
   let hold = Qwen4ExpHCWindow.MixerHold()
   hold.inputs = (b, h, inj)
   hold.finish = { mixed, up in Qwen4ExpWeightWarm.beforeMLP(mixed, mixerUp: up, weights: sharedW, anchor: b) }
   return hold
  }
  func pairMLP(_ x: Qwen4ExpHCWindow.MixerHold, _ y: Qwen4ExpHCWindow.MixerHold)
   -> ((rows: MLXArray, residual: Res), (rows: MLXArray, residual: Res))?
  {
   Qwen4ExpWeightWarm.$pairTouch.withValue(touch) {
    let p = layer.pairedMLPMixers(x, y); return p.first.flatMap { a in p.second.map { (a, $0) } }
   }
  }
  let mlpA: (rows: MLXArray, residual: Res), mlpB: (rows: MLXArray, residual: Res)
  let mlpC: (rows: MLXArray, residual: Res), mlpD: (rows: MLXArray, residual: Res)
  if let hA = makeHold(branchA, mixA.0, mixA.2), let hB = makeHold(branchB, mixB.0, mixB.2),
   let hC = makeHold(branchC, mixC.0, mixC.2), let hD = makeHold(branchD, mixD.0, mixD.2),
   let p1 = pairMLP(hA, hB), let p2 = pairMLP(hC, hD)
  {
   (mlpA, mlpB) = p1; (mlpC, mlpD) = p2
  } else {
   func solo(_ b: MLXArray, _ h: MLXArray, _ inj: MLXArray) -> (rows: MLXArray, residual: Res) {
    Qwen4ExpWeightWarm.$pairTouch.withValue(touch) {
     if mlpHC.canInjectThenProject(branch: b, hyper: h, injection: inj) {
      var up: MLXArray?
      let o = mlpHC.injectThenProject(branch: b, hyper: h, injection: inj) { up = $0.weight }
      let r = Qwen4ExpWeightWarm.beforeMLP(o.1, mixerUp: up, weights: sharedW, anchor: b)
      return (r, .pending(branch: r, hyper: o.0, injection: o.2))
     }
     let o = mlpHC(layer.materialize(.pending(branch: b, hyper: h, injection: inj)))
     let r = Qwen4ExpWeightWarm.beforeMLP(o.0, mixerUp: nil, weights: sharedW, anchor: b)
     return (r, .pending(branch: r, hyper: o.1, injection: o.2))
    }
   }
   mlpA = solo(branchA, mixA.0, mixA.2); mlpB = solo(branchB, mixB.0, mixB.2)
   mlpC = solo(branchC, mixC.0, mixC.2); mlpD = solo(branchD, mixD.0, mixD.2)
  }

  let moeA: MLXArray, moeB: MLXArray, moeC: MLXArray, moeD: MLXArray
  if Qwen4ExpQuadExperts.isServed,
   let qMoE = Qwen4ExpQuadExperts.run(layer.mlp, mlpA.rows, mlpB.rows, mlpC.rows, mlpD.rows)
  {
   (moeA, moeB, moeC, moeD) = qMoE
  } else {
   let ab = layer.pairedBranches(mlpA.rows, mlpB.rows), cd = layer.pairedBranches(mlpC.rows, mlpD.rows)
   guard let b1 = ab.1, let d1 = cd.1 else {
    Self.logAbort("moe-pair", i, positionB); alive = false
    return submitSolo(mlpA.residual.replacingBranch(ab.0), layerSubmission)
   }
   (moeA, moeB, moeC, moeD) = (ab.0, b1, cd.0, d1)
  }
  let nextA = mlpA.residual.replacingBranch(moeA)
  resB = mlpB.residual.replacingBranch(moeB)
  resC = mlpC.residual.replacingBranch(moeC)
  resD = mlpD.residual.replacingBranch(moeD)
  completed += 1
  if let layerSubmission, case .pending(let bA, _, _) = nextA {
   Qwen4ExpDecodeProfile.timed("submit") { layerSubmission.submit(bA, paired: moeC) }
   if layer.hasPLE, Qwen4ExpCopyPrefix.earlyStates, i < Qwen4ExpCopyPrefix.layerCount,
    let st = stateA.replayStageArrays(modelLayerIndex: Qwen4ExpNGramGeometry.recurrentLayerIndex(i))
   {
    try? withError { fault in asyncEval(st); try fault.check() }
   }
  }
  return nextA
 }

 private static func roots(_ r: Res) -> [MLXArray] {
  switch r {
  case .hidden(let h): [h]
  case .pending(let b, let h, let i): [b, h, i]
  }
 }

 func finish(owner: Qwen4ExpTextModelInner) {
  let chain = PagedLayerCache.finishAheadWindows(allViews)
  let rB = Self.roots(resB), rC = Self.roots(resC), rD = Self.roots(resD)
  let attnCount = owner.layers.prefix(depth).filter({ !$0.isLinear }).count
  guard let scope else { return }
  guard alive, completed == depth, let pred = scope.prediction,
   viewsB.count == attnCount, viewsC.count == attnCount, viewsD.count == attnCount,
   let sB = stateB.detachedStagedEvaluationRoots(for: indices),
   let sC = stateC.detachedStagedEvaluationRoots(for: indices),
   let sD = stateD.detachedStagedEvaluationRoots(for: indices)
  else {
   Self.logAbort("finish", completed, positionB)
   scope.extraRoots.append(contentsOf: rB + rC + rD)
   return
  }
  let sort = SwitchGLUSortScope.minimumAssignments
  let hcOn = Qwen4ExpHCWindow.current != nil, tileOn = Qwen4ExpVerifyTile8.window != nil
  let stream = MLX.Stream.defaultStream, allLayers = Array(0 ..< depth)
  func makeP(
   _ toks: [Int], _ pos: Int, _ res: Res, _ ev: Eval,
   _ evRoots: [MLXArray], _ views: [PagedLayerCache], _ ch: PagedLayerCache.AheadChain?
  ) -> Qwen4ExpSpeculativeVerifyPrefix {
   let p = Qwen4ExpSpeculativeVerifyPrefix(
    owner: owner, requestID: pred.id, expectedTokens: toks, expectedPosition: pos,
    layerIndices: allLayers, stateIndices: indices, residual: res, detachedEvaluation: ev,
    sortMinimumAssignments: sort, hcWindowActive: hcOn, verifyTile8Active: tileOn,
    stream: stream, evaluationRoots: evRoots, attentionViews: views, attentionChain: ch)
   p.isAdjacent = true
   return p
  }
  let pD = makeP(tokensD, positionB + 8, resD, stateD, rD + sD, viewsD, chain)
  let pC = makeP(tokensC, positionB + 4, resC, stateC, rC + sC, viewsC, nil)
  let pB = makeP(tokensB, positionB, resB, stateB, rB + sB, viewsB, nil)
  pC.pairLead = pD; pB.pairLead = pC
  scope.prefix = pB
  scope.extraRoots.append(contentsOf: pC.evaluationRoots + pD.evaluationRoots)
  for _ in 0 ..< 3 { Qwen4ExpCopyPrefix.recordBuilt(layers: depth, attentionLayers: attnCount) }
  if Self.logEnabled {
   FileHandle.standardError.write(Data("[qwen4-quad16] built B/C/D pos=\(positionB)\n".utf8))
  }
 }

 static func pickHeads(
  planeHead: Qwen4ExpPlaneHead, lmHead: Linear?, mixer: Qwen4ExpGatedResidual,
  last: Qwen4ExpDecoderLayer, tokensA: MLXArray, mixedA: MLXArray,
  adjB: Qwen4ExpSpeculativeVerifyPrefix, adjC: Qwen4ExpSpeculativeVerifyPrefix,
  adjD: Qwen4ExpSpeculativeVerifyPrefix, limit: Int, scope: CBv2MTPCopyPrefixScope.Adjacent
 ) -> (tokens: MLXArray, nonFinite: MLXArray)? {
  let rB = last.materialize(adjB.residual), mB = mixer.mix(rB)
  let rC = last.materialize(adjC.residual), mC = mixer.mix(rC)
  let rD = last.materialize(adjD.residual), mD = mixer.mix(rD)
  let ok = tokensA.shape == [1, 4] && adjB.expectedTokens.count == 4
   && adjC.expectedTokens.count == 4 && adjD.expectedTokens.count == 4
  let aTail = ok ? tokensA[0, 1...].asType(.int32) : nil
  func i32(_ v: [Int]) -> MLXArray { MLXArray(v.map(Int32.init)) }

  typealias Pick = (tokens: MLXArray, nonFinite: MLXArray)
  var picked: (a: Pick, b: Pick, c: Pick, d: Pick)?
  if planeHead.admitQuad16(limit: limit) {
   let s16 = aTail.map { concatenated([$0, i32(adjB.expectedTokens + adjC.expectedTokens + adjD.expectedTokens + [-1])], axis: 0) }
   picked = planeHead.pickQuad16(lmHead, a: mixedA, b: mB, c: mC, d: mD, limit: limit, seedTokens: s16)
  }
  if picked == nil, planeHead.admitPair8(limit: limit) {
   let sAB = aTail.map { concatenated([$0, i32(adjB.expectedTokens + [-1])], axis: 0) }
   let sCD = ok ? i32(Array(adjC.expectedTokens.dropFirst()) + adjD.expectedTokens + [-1]) : nil
   if let ab = planeHead.pickPair8(lmHead, a: mixedA, b: mB, limit: limit, seedTokens: sAB),
    let cd = planeHead.pickPair8(lmHead, a: mC, b: mD, limit: limit, seedTokens: sCD)
   { picked = (ab.a, ab.b, cd.a, cd.b) }
  }
  guard let p = picked else { return nil }
  adjB.materializedResidual = rB; adjB.pickedHead = (p.b.tokens, p.b.nonFinite, limit)
  adjC.materializedResidual = rC; adjC.pickedHead = (p.c.tokens, p.c.nonFinite, limit)
  adjD.materializedResidual = rD; adjD.pickedHead = (p.d.tokens, p.d.nonFinite, limit)
  scope.extraRoots += [rB, p.b.tokens, p.b.nonFinite, rC, p.c.tokens, p.c.nonFinite, rD, p.d.tokens, p.d.nonFinite]
  return p.a
 }

 static func prepare(textModel: Qwen4ExpTextModel) {
  lock.withLock { verifiedFlag = false }
  guard enabled, textModel.configuration.modelType.hasPrefix("qwen4_moe"),
   Device.defaultDevice().deviceType == .gpu
  else { return }
  let inner = textModel.model
  guard inner.layers.count >= 4,
   inner.layers[0 ..< 3].allSatisfy({ $0.isLinear && $0.linearAttn != nil }),
   !inner.layers[3].isLinear, let qsa3 = inner.layers[3].selfAttn,
   let kind3 = textModel.cbv2LayerKinds.first
  else { return }

  let start = DispatchTime.now().uptimeNanoseconds
  CBv2DeferredHostFill.resolveBeforeEvaluation()
  let idsP = MLXArray((11 ..< 27).map(Int32.init)).reshaped([1, 16])
  let tA: [Int32] = [101, 102, 103, 104], tB: [Int32] = [205, 206, 207, 208]
  let tC: [Int32] = [309, 310, 311, 312], tD: [Int32] = [413, 414, 415, 416]
  let idsA = MLXArray(tA).reshaped([1, 4]), idsB = MLXArray(tB).reshaped([1, 4])
  let idsC = MLXArray(tC).reshaped([1, 4]), idsD = MLXArray(tD).reshaped([1, 4])
  let kB = tB.map(Int.init), kC = tC.map(Int.init), kD = tD.map(Int.init)

  let ok: Bool = textModel.hcWindow.withWindow(idsA) {
   textModel.verifyTile8.withWindow(idsA) {
    (try? withError { fault -> Bool in
     let sub = Array(0 ..< 4), stIdx = inner.copyPrefixStateIndices(sub), want = Set(stIdx)
     let subSpecs = textModel.cbv2RecurrentStateSpec.layers.filter { want.contains($0.modelLayerIndex) }
     guard !stIdx.isEmpty, subSpecs.count == want.count else { return false }
     let cfg = PagedKVPoolConfig(
      pageSize: 16, capacityBytes: 4 << 20, dtype: .bfloat16,
      maxPrefillChunk: 64, nominalMaxSequenceLength: 64, segmentSizeBytes: 4 << 20)
     let recSpec = CBv2RecurrentStateSpec(layers: subSpecs)
     func makeRig() throws -> (PagedKVBackend, [CBv2SequenceKV?], PagedLayerCache?, CBv2RecurrentRequestState) {
      let b = try PagedKVBackend(layerKinds: [kind3], config: cfg)
      let s = try b.makeSequenceState(layerKinds: [kind3], promptLength: 16, maxLength: 64)
      guard let row = s[0] else { return (b, s, nil, try CBv2RecurrentRequestState(spec: recSpec)) }
      let c = b.makeLayerCaches()[0]
      c.setRetainsChunkForBorrowers(false); c.setRows([row])
      return (b, s, c, try CBv2RecurrentRequestState(spec: recSpec))
     }
     let (bQ, sq, cQOpt, recQ) = try makeRig(); defer { bQ.release(sq) }
     let (bR, sr, cROpt, recR) = try makeRig(); defer { bR.release(sr) }
     guard let cQ = cQOpt, let cR = cROpt else { return false }

     func runPass(
      _ rec: CBv2RecurrentRequestState, _ c: PagedLayerCache?,
      _ ids: MLXArray, _ ls: [Int], _ cap: Bool, _ keep: Int? = nil
     ) throws -> Res {
      let ev = try rec.bind()
      var r = Res.hidden(inner.embedAndTile(ids))
      for i in ls {
       r = inner.layers[i].cbv2ForwardDeferred(
        r, inputIds: ids, modelLayerIndex: i, attentionCache: i == 3 ? c : nil,
        recurrentState: [ev], positionIds: nil, captureRecurrentWindow: cap)
      }
      let rts = try ev.evaluate()
      try checkedEval(Self.roots(r) + rts + (c?.innerState() ?? []))
      if let keep { try ev.commit(keepPositions: keep) } else { try ev.commit() }
      return r
     }

     _ = try runPass(recQ, cQ, idsP, sub, false); _ = try runPass(recR, cR, idsP, sub, false)
     guard cQ.offset == 16, cR.offset == 16 else { return false }
     cQ.mtpSerializesRectangularAttention = true; cR.mtpSerializesRectangularAttention = true
     let qA = try recQ.bind()
     guard let qB = qA.makeAdjacentEvaluation(stIdx),
      let qC = Eval.detachedChain(stIdx), let qD = Eval.detachedChain(stIdx)
     else { return false }

     let warmSeed16 = concatenated([idsA[0, 1...].asType(.int32), MLXArray(tB + tC + tD + [-1])], axis: 0)
     let lane = Qwen4ExpQuadLane(
      scope: nil, depth: 4, positionB: 20, tokensB: kB, tokensC: kC, tokensD: kD,
      idsB: idsB, idsC: idsC, idsD: idsD, stateB: qB, stateC: qC, stateD: qD, indices: stIdx,
      resB: .hidden(inner.embedAndTile(idsB)), resC: .hidden(inner.embedAndTile(idsC)),
      resD: .hidden(inner.embedAndTile(idsD)))
     var qResA = Res.hidden(inner.embedAndTile(idsA))
     for i in sub {
      qResA = lane.stepLayer(
       inner.layers[i], at: i, currentA: qResA, idsA: idsA, stateA: qA,
       attentionCache: i == 3 ? cQ : nil, submitFirstMixer: nil, layerSubmission: nil)
     }
     let chain = PagedLayerCache.finishAheadWindows(lane.allViews)
     guard lane.alive, lane.completed == 4,
      lane.viewsB.count == 1, lane.viewsC.count == 1, lane.viewsD.count == 1,
      let sB = qB.detachedStagedEvaluationRoots(for: stIdx),
      let sC = qC.detachedStagedEvaluationRoots(for: stIdx),
      let sD = qD.detachedStagedEvaluationRoots(for: stIdx)
     else { return false }
     let sA = try qA.evaluate()
     try checkedEval(Self.roots(qResA) + Self.roots(lane.resB) + Self.roots(lane.resC) + Self.roots(lane.resD) + sA + sB + sC + sD + cQ.innerState())
     try qA.commit(keepPositions: 4)
     for v in [lane.viewsB[0], lane.viewsC[0], lane.viewsD[0]] {
      guard cQ.canAdoptAhead(v) else { return false }
      qsa3.adoptAhead(v, into: cQ)
     }
     chain?.restoreAfterAdoption()
     guard cQ.offset == 32 else { return false }

     var ref = [Res]()
     for w in [idsA, idsB, idsC, idsD] { ref.append(try runPass(recR, cR, w, sub, true, 4)) }
     guard cR.offset == 32 else { return false }
     let last = inner.layers[3], mixer = inner.hyperConnectionMixer
     func bitEq(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
      let dt: DType = a.dtype.size == 4 ? .uint32 : .uint16
      return arrayEqual(a.view(dtype: dt), b.view(dtype: dt))
     }
     let gotM = [qResA, lane.resB, lane.resC, lane.resD].map { mixer.mix(last.materialize($0)) }
     var checks = zip(gotM, ref.map { mixer.mix(last.materialize($0)) }).map(bitEq)
     for idx in stIdx {
      guard let gR = qD.detachedStagedEvaluationRoots(for: [idx]),
       let wS = recR.state(modelLayerIndex: idx), let wC = wS.conv, let wM = wS.ssm,
       gR.count >= 2, gR[0].shape == wC.shape, gR[1].shape == wM.shape
      else { return false }
      checks += [bitEq(gR[0], wC), bitEq(gR[1], wM)]
     }

     if let spec0 = subSpecs.first(where: { $0.modelLayerIndex == 0 }) {
      let rpS = CBv2RecurrentStateSpec(layers: [spec0])
      let rpQ = try CBv2RecurrentRequestState(spec: rpS), rpR = try CBv2RecurrentRequestState(spec: rpS)
      _ = try runPass(rpQ, nil, idsA, [0], true, 2); _ = try runPass(rpR, nil, idsA, [0], true, 2)
      let pA = try rpQ.bind(), l0 = inner.layers[0]
      guard let pB = pA.makeAdjacentEvaluation([0]), let pC = Eval.detachedChain([0]), let pD = Eval.detachedChain([0]) else { return false }
      let pL = Qwen4ExpQuadLane(
       scope: nil, depth: 1, positionB: 8, tokensB: kB, tokensC: kC, tokensD: kD,
       idsB: idsB, idsC: idsC, idsD: idsD, stateB: pB, stateC: pC, stateD: pD, indices: [0],
       resB: .hidden(inner.embedAndTile(idsB)), resC: .hidden(inner.embedAndTile(idsC)), resD: .hidden(inner.embedAndTile(idsD)))
      let pOutA = pL.stepLayer(l0, at: 0, currentA: .hidden(inner.embedAndTile(idsA)), idsA: idsA, stateA: pA, attentionCache: nil, submitFirstMixer: nil, layerSubmission: nil)
      guard pL.alive, pL.completed == 1, let psD = pD.detachedStagedEvaluationRoots(for: [0]) else { return false }
      let ps = (try pA.evaluate()) + (pB.detachedStagedEvaluationRoots(for: [0]) ?? []) + (pC.detachedStagedEvaluationRoots(for: [0]) ?? []) + psD
      try checkedEval(Self.roots(pOutA) + Self.roots(pL.resD) + ps)
      try pA.commit(keepPositions: 4)
      var pRef = Res.hidden(inner.embedAndTile(idsA))
      for w in [idsA, idsB, idsC, idsD] { pRef = try runPass(rpR, nil, w, [0], true, 4) }
      checks.append(bitEq(mixer.mix(l0.materialize(pL.resD)), mixer.mix(l0.materialize(pRef))))
     }
     try fault.check(); try checkedEval([warmSeed16] + checks); try fault.check()
     return checks.allSatisfy { $0.item(Bool.self) }
    }) ?? false
   }
  }

  let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
  if ok {
   lock.withLock { verifiedFlag = true }
   FileHandle.standardError.write(
    Data(String(format: "[qwen4-quad16] ok (0-ULP 4-layer+QSA+replay check, %.0f ms)\n", ms).utf8))
  } else {
   FileHandle.standardError.write(
    Data(String(format: "[qwen4-quad16] ERR: 4-layer self-check failed (%.0f ms)\n", ms).utf8))
  }
 }
}
