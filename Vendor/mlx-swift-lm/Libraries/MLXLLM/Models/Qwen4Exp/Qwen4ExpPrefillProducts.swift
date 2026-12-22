import Foundation
import MLX
import MLXLMCommon

/// A matched pair for exactly 4096 sorted assignments. The two endpoints
/// share a private BF16 layout. The combine always sees ordinary sorted rows.
struct Qwen4ExpPrefillProducts {
 typealias Panel = Qwen4ExpPrefillMoEAhead.Panel
 typealias Bank = Qwen4ExpSparseMoePrefill.Bank
 typealias Sorted = Qwen4ExpPrefillMoE.Sorted

 let up: Panel
 let down: Panel
 var blocked: Bool = false
 var queued: Bool = false

 private static let wantBlocked: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_DOWN_BLOCKED"] == "1"  // off: the prompt pass was slower with all three

 private static let wantQueues: Bool = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PREFILL_MOE_QUEUES"] == "1"  // off: the prompt pass was slower with all three

 // These opt-ins reuse the selected down panel with different input offsets.
 static var requested: Bool { wantBlocked || wantQueues }

 private static func verified() -> Bool {
  Qwen4ExpNAXGateUp.servesVerified("pfmoe-regfast gateup+swiglu bm32", rows: 4096, experts: 256)
   && Qwen4ExpNAXGateUp.servesVerified("pfmoe-regfast down bm32", rows: 4096, experts: 256)
 }

 func matching(
  regFast: Bool, nax: Qwen4ExpNAXGateUp.Options?, tokens: Int,
  upBank: Bank, downBank: Bank
 ) -> Self? {
  guard regFast, nax?.rowMap == true, nax?.swiGLU == true, nax?.down == true,
   tokens == 512,
   up.matches(upBank), down.matches(downBank), Self.verified()
  else { return nil }
  return self
 }

 func activate(_ x: MLXArray, _ sorted: Sorted) -> [MLXArray]? {
  if queued {
   guard let short: MLXArray = up.launchQueue(x, sorted, queue: 1, blocked: blocked),
    let long: MLXArray = up.launchQueue(x, sorted, queue: 2, blocked: blocked)
   else { return nil }
   return [short, long]
  }
  guard let y: MLXArray = up.launchPanel(x, sorted, sorted.rowMap, blocked: blocked)
  else { return nil }
  return [y]
 }

 func projectDown(_ first: MLXArray, _ second: MLXArray?, _ sorted: Sorted) -> MLXArray? {
  if queued {
   guard let second: MLXArray = second else { return nil }
   return down.launchQueue(first, sorted, queue: 3, blocked: blocked, second: second)
  }
  return down.launchPanel(first, sorted, nil, blocked: blocked)
 }

 private static func eligible(_ panel: Panel, gateUp: Bool) -> Bool {
  let shape: [Int] = gateUp ? [256, 1024, 256] : [256, 2048, 64]
  return panel.gateUp == gateUp && panel.bank.weight.shape == shape
   && !panel.bn256 && !panel.sb20 && !panel.merged && !panel.pairedK
   && (gateUp || !panel.oneRow)
 }

 static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
  let unavailable: String = "verified 512-row panel pair unavailable"
  var layoutCheck: (enabled: Bool, reason: String) = (false, wantBlocked ? unavailable : "disabled")
  var queueCheck: (enabled: Bool, reason: String) = (false, wantQueues ? unavailable : "disabled")
  defer {
   let layout: String = layoutCheck.enabled ? "blocked" : "row-major"
   let launches: String = queueCheck.enabled ? "split" : "single"
   let lineA: String = "[qwen4-prefill-down] \(layout) - \(layoutCheck.reason)\n"
   let lineB: String = "[qwen4-prefill-queues] \(launches) - \(queueCheck.reason)\n"
   FileHandle.standardError.write(Data((lineA + lineB).utf8))
  }
  guard requested, !layers.isEmpty,
   Qwen4ExpPrefillMoERegFast.applies(tokens: 512),
   verified(), Qwen4ExpPrefillMoE.verdict("sort bm32") == true
  else { return }
  var pairs: [Self] = []
  for layer in layers {
   guard let up: Panel = layer.promptPanels.up, let down: Panel = layer.promptPanels.down,
    eligible(up, gateUp: true), eligible(down, gateUp: false),
    let banks: (gateUp: Bank, down: Bank) = Qwen4ExpSparseMoePrefill.expertBanks(layer.mlp.switchMLP),
    up.matches(banks.gateUp), down.matches(banks.down)
   else { return }
   pairs.append(Self(up: up, down: down))
  }
  if wantBlocked { layoutCheck = validate(pairs, blocked: true, queued: false) }
  if wantQueues { queueCheck = validate(pairs, blocked: layoutCheck.enabled, queued: true) }
  guard layoutCheck.enabled || queueCheck.enabled else { return }
  for (layer, pair) in zip(layers, pairs) {
   var selected: Self = pair
   selected.blocked = layoutCheck.enabled
   selected.queued = queueCheck.enabled
   layer.promptPanels.products = selected
  }
 }

 private enum Route: String { case uniform, skewed, boundary, full }

 private static func validate(_ pairs: [Self], blocked: Bool, queued: Bool) -> (Bool, String) {
  let routes: [Route] = queued ? [.boundary, .uniform, .full] : [.uniform, .skewed]
  var reason: String = "launch failed"
  do {
   let passed: Bool = try withError { fault -> Bool in
    for route in routes {
     reason = "sort failed on \(route.rawValue)"
     guard let probe: Probe = Probe(route, queued: queued),
      probe.sameOrder() else { return false }
     for (i, pair) in pairs.enumerated() {
      reason = "check failed on \(route.rawValue), layer \(i)"
      var trial: Self = pair
      trial.blocked = blocked
      trial.queued = queued
      guard try trial.check(probe) else { return false }
      try fault.check()
     }
    }
    return true
   }
   guard passed else { return (false, reason) }
  } catch { return (false, reason) }
  let cases: String = queued ? "1/16/17/32/33 and empty queues" : "uniform and skewed"
  return (true, "\(cases) SwiGLU, down and combine bits match in \(pairs.count) layers")
 }

 private struct Probe {
  let sorted: Sorted
  let trial: Sorted
  let restore: MLXArray?
  let x: MLXArray
  let weights: MLXArray
  let gate: MLXArray
  let shared: MLXArray

  init?(_ kind: Route, queued: Bool) {
   // Deal each run round-robin across tokens. No run exceeds 512,
   // so all eight experts of every token are distinct.
   var counts: [Int] = []
   switch kind {
   case .uniform: counts = Array(repeating: 16, count: 256)
   case .skewed:
    counts = Array(repeating: 512, count: 6)
    for _ in 0 ..< 16 { counts += [1, 17, 15, 31] }
   case .boundary:
    for _ in 0 ..< 40 { counts += [1, 16, 17, 32, 33] }
    counts.append(136)
   case .full: counts = Array(repeating: 32, count: 128)
   }
   var flat: [UInt32] = Array(repeating: 0, count: 4096)
   var slot: Int = 0
   for (expert, count) in counts.enumerated() {
    for _ in 0 ..< count {
     flat[slot % 512 * 8 + slot / 512] = UInt32(expert)
     slot += 1
    }
   }
   let ids: MLXArray = MLXArray(flat)
   func reference() -> (MLXArray, MLXArray, MLXArray) {
    let order: MLXArray = argSort(ids)
    return (ids[order], argSort(order), order.floorDivide(8).asType(.uint32))
   }
   guard let route: Sorted = Qwen4ExpPrefillMoE.sort(
    flat: ids, tileRows: 32, reference: reference) else { return nil }
   sorted = route
   if queued {
    guard let split: Sorted = Qwen4ExpPrefillMoE.sort(
     flat: ids, tileRows: 32, queues: true, reference: reference) else { return nil }
    trial = split
    // Independent reassembly from the known expert lengths. Never
    // read the GPU's queue counts or trust its offsets as an oracle.
    var next: [Int] = [0, 4096]
    var order: [UInt32] = []
    for count in counts {
     for start in stride(from: 0, to: count, by: 32) {
      let length: Int = min(32, count - start)
      let q: Int = length <= 16 ? 0 : 1
      for _ in 0 ..< length {
       order.append(UInt32(next[q]))
       next[q] += 1
      }
     }
    }
    restore = MLXArray(order)
   } else {
    trial = route
    restore = nil
   }
   let seed: UInt64 = kind == .skewed ? 3400 : 3404
   x = MLXRandom.normal([512, 2048], key: MLXRandom.key(seed)).asType(.bfloat16)
   let logits: MLXArray = MLXRandom.normal([512, 8], key: MLXRandom.key(seed + 1))
   weights = MLX.softmax(logits, axis: -1).asType(.bfloat16)
   gate = MLXRandom.normal([1, 512, 1], key: MLXRandom.key(seed + 2)).asType(.bfloat16)
   shared = MLXRandom.normal([1, 512, 2048], key: MLXRandom.key(seed + 3)).asType(.bfloat16)
  }

  func sameOrder() -> Bool {
   !trial.queued || (Qwen4ExpPrefillMoE.sameBits(sorted.ids, trial.ids)
    && Qwen4ExpPrefillMoE.sameBits(sorted.inverse, trial.inverse)
    && Qwen4ExpPrefillMoE.sameBits(sorted.rowMap, trial.rowMap))
  }

  func combine(_ down: MLXArray) -> MLXArray {
   let rows: MLXArray = MLX.squeezed(down, axis: -2)
   let shape: [Int] = [1, 512, 2048]
   if let fused: MLXArray = Qwen4ExpMoEPrefillCombine.apply(
    sortedOutputs: rows, inverseOrder: sorted.inverse, weights: weights,
    sharedGate: gate, sharedY: shared, outputShape: shape)
   { return fused }
   let routed: MLXArray = weightedExpertUnsort(
    sortedOutputs: rows, inverseOrder: sorted.inverse, weights: weights)
   return Qwen4ExpFusions.sharedExpertCombine(routed.reshaped(shape), gate, shared)
  }
 }

 private func check(_ probe: Probe) throws -> Bool {
  let sorted: Sorted = probe.sorted
  let reference: MLXArray = up.project(probe.x, sorted, sorted.rowMap)
  guard let candidate: [MLXArray] = activate(probe.x, probe.trial),
   let got: MLXArray = projectDown(candidate[0], queued ? candidate[1] : nil, probe.trial)
  else { return false }
  // Load check only. The serving down reads the producer's storage directly.
  func rows(_ x: MLXArray) -> MLXArray {
   blocked ? x.transposed(1, 0, 2).reshaped([4096, 1, 512]) : x
  }
  let restored: MLXArray
  if let order: MLXArray = probe.restore {
   let both: MLXArray = concatenated([rows(candidate[0]), rows(candidate[1])], axis: 0)
   restored = both[order]
  } else {
   restored = rows(candidate[0])
  }
  let want: MLXArray = down.project(reference, sorted, nil)
  let wantMix: MLXArray = probe.combine(want)
  let gotMix: MLXArray = probe.combine(got)
  CBv2DeferredHostFill.resolveBeforeEvaluation()
  try checkedEval(reference, restored, want, got, wantMix, gotMix)
  return Qwen4ExpPrefillMoE.sameBits(reference, restored)
   && Qwen4ExpPrefillMoE.sameBits(want, got)
   && Qwen4ExpPrefillMoE.sameBits(wantMix, gotMix)
 }
}
