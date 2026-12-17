// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The sparse block of two adjacent verify windows in one front and one tail.
//
// In gunjoh001's pair of copied windows (27e16b69) the DeltaNet inputs of both
// are one launch of eight rows, the experts two launches of four. Here the
// kernels the four-row windows use take the eight rows of both: their bands put
// the readers of one expert beside each other whatever their window. No expert
// is de-duplicated and nothing is sorted: each row keeps its own products,
// roundings and order of additions. Nothing but the launches changes: the pair
// loop, both windows' states and what the second window may not do stay as they
// are.
//
// The launches are compared at load with two four-row launches of the routes in
// use, every output, on real banks; a difference or an error keeps two
// launches. `DARKBLOOM_QWEN4_MTP_PAIR_EXPERTS=0` keeps them too.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPairExperts {
    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_EXPERTS")
    private static let routerEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_ROUTER")
    private static let frontSharedEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_FRONT_SHARED")
    private static let routeOnceEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_ROUTE_ONCE")
    private static let tailOptEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_TAIL_OPT")
    /// What serving takes now, always within what passed at load. A lab process
    /// may change it between requests.
    nonisolated(unsafe) static var live = enabled
    /// Joint blocks built (the lab's proof that the switch acts).
    nonisolated(unsafe) static var served = 0

    /// One window's input of its sparse block, handed out by
    /// `Qwen4ExpDecoderLayer.cbv2ForwardDeferred` instead of the block's result.
    final class Held {
        var rows: MLXArray?
    }

    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed

    private enum FrontPlan {
        case direct(Launch)
        case routeOnce(route: Launch, front: Launch)
    }

    private enum TailPlan {
        case direct(Launch)
        case dedup(compact: Launch, dedup: Launch, combine: Launch)
    }

    private enum RouterPlan {
        case twoLaunches
        case pairedKernel(Launch)
        case decodeApplyPair
    }

    private struct Selection {
        let stream: StreamOrDevice
        let router: RouterPlan
        let front: FrontPlan
        let tail: TailPlan
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected: Selection?

    private static func current() -> Selection? {
        guard live, let found = lock.withLock({ selected }), found.stream == .default
        else { return nil }
        return found
    }
    static var isServed: Bool { current() != nil }

    private struct ExpertBanks {
        let gate: Packed
        let up: Packed
        let gateLogit: Packed
        let down: Packed
        let routed: (gateUp: Packed, down: Packed)

        init?(_ block: Qwen35SparseMoeBlock) {
            typealias Folds = Qwen4ExpMoEDecodeFolds
            guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                let gate = Folds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
                let up = Folds.qmvPacking(block.sharedExpert.upProj, rows: 4),
                let gateLogit = Folds.qmvPacking(block.sharedExpertGate, rows: 4),
                let down = Folds.qmvPacking(block.sharedExpert.downProj, rows: 4),
                let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32))
            else { return nil }
            let shapes: Bool =
                gate.weight.shape == [512, 512] && up.weight.shape == [512, 512]
                && gateLogit.weight.shape == [1, 512] && down.weight.shape == [2048, 128]
            let groups: Bool =
                gate.groupSize == 128 && up.groupSize == 128 && gateLogit.groupSize == 64
                && down.groupSize == 128
            let bits: Bool =
                gate.bits == 8 && up.bits == 8 && gateLogit.bits == 8 && down.bits == 8
            let routed: Bool =
                banks.gateUp.bits == 4 && banks.gateUp.groupSize == 64
                && banks.gateUp.weight.shape == [256, 1024, 256]
                && banks.down.bits == 4 && banks.down.groupSize == 64
                && banks.down.weight.shape == [256, 2048, 64]
            guard shapes, groups, bits, routed else { return nil }
            self.gate = gate
            self.up = up
            self.gateLogit = gateLogit
            self.down = down
            self.routed = (banks.gateUp, banks.down)
        }
    }

    private static let pairedRouterKernel = MLXFast.metalKernel(
        name: "qwen4_pair_router_gemv",
        inputNames: ["x", "x2", "w"],
        outputNames: ["y", "y2"],
        source: """
            constexpr int TN = 4;
            constexpr int BLOCK_N = 32 * TN;
            const uint lane = thread_index_in_simdgroup;
            const uint n = threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup;
            if (n >= uint(N)) { return; }
            const device T* mat = w + size_t(n) * K;
            float result[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) { result[r] = 0.0f; }
            int bn = int(lane) * TN;
            _Pragma("clang loop unroll_count(4)")
            for (int i = 0; i < K / BLOCK_N; ++i) {
              const metal::vec<T, 4> wv = *(const device metal::vec<T, 4>*)(mat + bn);
              #pragma unroll
              for (int r = 0; r < 4; ++r) {
                const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x + size_t(r) * K + bn);
                result[r] += wv[0] * float(xv[0]);
                result[r] += wv[1] * float(xv[1]);
                result[r] += wv[2] * float(xv[2]);
                result[r] += wv[3] * float(xv[3]);
              }
              #pragma unroll
              for (int r = 0; r < 4; ++r) {
                const metal::vec<T, 4> xv = *(const device metal::vec<T, 4>*)(x2 + size_t(r) * K + bn);
                result[4 + r] += wv[0] * float(xv[0]);
                result[4 + r] += wv[1] * float(xv[1]);
                result[4 + r] += wv[2] * float(xv[2]);
                result[4 + r] += wv[3] * float(xv[3]);
              }
              bn += BLOCK_N;
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
              float acc = result[r];
              for (ushort sn = 16; sn >= 1; sn >>= 1) {
                acc += simd_shuffle_down(acc, sn);
              }
              if (lane == 0u) {
                if (r < 4) {
                  y[size_t(r) * N + n] = static_cast<T>(acc);
                } else {
                  y2[size_t(r - 4) * N + n] = static_cast<T>(acc);
                }
              }
            }
            """,
        ensureRowContiguous: true)

    private static func makePairedRouterLaunch() -> Launch {
        pairedRouterKernel.prepare(
            template: [("T", DType.bfloat16), ("K", 2048), ("N", 256)],
            grid: (32, 128, 1), threadGroup: (32, 2, 1),
            outputShapes: [[1, 4, 256], [1, 4, 256]], outputDTypes: [.bfloat16, .bfloat16])
    }

    private static func routePair(
        _ router: RouterPlan, _ gate: Linear, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        switch router {
        case .pairedKernel(let launch):
            if Qwen4ExpRouterGEMV.isEnabled,
                ObjectIdentifier(type(of: gate)) == ObjectIdentifier(Linear.self),
                gate.bias == nil, gate.weight.dtype == .bfloat16, gate.weight.shape == [256, 2048]
            {
                let out = launch([first, second, gate.weight])
                if out.count == 2 { return (out[0], out[1]) }
            }
        case .decodeApplyPair:
            if let pair = Qwen4ExpRouterGEMV.applyPair(gate, first, second) {
                return pair
            }
        case .twoLaunches:
            break
        }
        guard let logitsA = Qwen4ExpRouterGEMV.apply(gate, first),
            let logitsB = Qwen4ExpRouterGEMV.apply(gate, second)
        else { return nil }
        return (logitsA, logitsB)
    }

    private static func front(
        _ plan: FrontPlan, _ banks: ExpertBanks, _ first: MLXArray, _ second: MLXArray,
        _ logits: (MLXArray, MLXArray)
    ) -> [MLXArray]? {
        guard first.shape == [1, 4, 2048], second.shape == [1, 4, 2048],
            first.dtype == .bfloat16, second.dtype == .bfloat16,
            logits.0.size == 4 * 256, logits.1.size == 4 * 256,
            logits.0.dtype == .bfloat16, logits.1.dtype == .bfloat16
        else { return nil }
        let weights = [banks.gate, banks.up, banks.gateLogit, banks.routed.gateUp]
        var inputs = [first, second]
        for q in weights { inputs += [q.weight, q.scales, q.biases] }
        switch plan {
        case .direct(let launch):
            inputs += [logits.0.reshaped(4, 256), logits.1.reshaped(4, 256)]
            let out = launch(inputs)
            return out.count == 5 ? out : nil
        case .routeOnce(let route, let frontLaunch):
            let routed = route([logits.0.reshaped(4, 256), logits.1.reshaped(4, 256)])
            guard routed.count == 2 else { return nil }
            inputs.append(routed[0])
            let out = frontLaunch(inputs)
            guard out.count == 3 else { return nil }
            return [out[0], out[1], out[2], routed[0], routed[1]]
        }
    }

    private static func tail(
        _ plan: TailPlan, _ banks: ExpertBanks, _ front: [MLXArray]
    ) -> (MLXArray, MLXArray)? {
        switch plan {
        case .direct(let launch):
            let out = launch([
                front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2],
                front[3], banks.routed.down.weight, banks.routed.down.scales,
                banks.routed.down.biases, front[4], front[1],
            ])
            return out.count == 2 ? (out[0], out[1]) : nil
        case .dedup(let compact, let dedup, let combine):
            let c = compact([front[3]])
            guard c.count == 4 else { return nil }
            let down = dedup([
                front[0], banks.down.weight, banks.down.scales, banks.down.biases, front[2],
                c[0], c[1], c[2], c[3], banks.routed.down.weight, banks.routed.down.scales,
                banks.routed.down.biases,
            ])
            guard down.count == 2 else { return nil }
            let combined = combine([down[0], down[1], front[4], front[1]])
            return combined.count == 2 ? (combined[0], combined[1]) : nil
        }
    }

    /// Each window's router launch (fused when selected), then one front and
    /// one tail over eight rows. Nil: the block runs once a window.
    static func experts(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard let found = current(), let banks = ExpertBanks(block),
            let logits = routePair(found.router, block.gate, first, second),
            let products = front(found.front, banks, first, second, logits)
        else { return nil }
        return tail(found.tail, banks, products)
    }

    // MARK: - Load-time comparison

    /// Real banks of the first, a middle and the last layer, three input
    /// scales, all five front outputs and the block's result, tied router
    /// scores, experts shared by all eight rows and the contraction case; then
    /// the compiled trace the layers replay against the block alone.
    static func prepare(_ model: Qwen4ExpTextModelInner) {
        lock.withLock { selected = nil }
        guard Qwen4ExpCopyPrefix.adjacentLayers > 0, enabled,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpAffineQMV.isEnabled()
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        let layers = spread(model.layers)
        var choiceDesc = "kept two launches"
        if let built = attempt({ try expertLaunches(layers.map(\.mlp)) }) {
            lock.withLock { selected = built.selection }
            let same = attempt { try replayMatches(layers) ? true : nil }
            if same != true {
                lock.withLock { selected = nil }
            } else {
                choiceDesc = built.summary
                // The other layers' traces would be built in the first paired round.
                _ = attempt { try warmTraces(model.layers) ? true : nil }
            }
        }
        served = 0
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message = "[qwen4-pair-experts] load-time self-check: \(choiceDesc), \(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static func attempt<T>(_ body: () throws -> T?) -> T? {
        let result = try? withError { error -> T? in
            let value = try body()
            try error.check()
            return value
        }
        return result ?? nil
    }

    private static func spread<T>(_ items: [T]) -> [T] {
        guard items.count > 2 else { return items }
        return [items[0], items[items.count / 2], items[items.count - 1]]
    }

    private static func half(_ x: MLXArray, _ window: Int) -> MLXArray {
        contiguous(x[0..., (window * 4) ..< (window * 4 + 4), 0...])
    }

    private static func expertLaunches(_ blocks: [Qwen35SparseMoeBlock]) throws
        -> (selection: Selection, summary: String)?
    {
        guard blocks.count == 3, let frontBaseline = Qwen4ExpExpertFront.pairedWindowsLaunch(),
            let tailBaseline = Qwen4ExpExpertTail.pairedWindowsLaunch()
        else { return nil }
        var bankList = [ExpertBanks]()
        var probeCases = [(bankIndex: Int, a: MLXArray, b: MLXArray, logits: (MLXArray, MLXArray))]()
        var routerCases = [(bankIndex: Int, a: MLXArray, b: MLXArray, ref: (MLXArray, MLXArray))]()
        for (i, block) in blocks.enumerated() {
            guard let banks = ExpertBanks(block) else { return nil }
            bankList.append(banks)
            for (j, factor) in [Float(1), 4, 0.05].enumerated() {
                let key = MLXRandom.key(UInt64(0x5041_4500 + 8 * i + j))
                let x = (MLXRandom.normal([1, 8, 2048], key: key) * factor).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let la = Qwen4ExpRouterGEMV.apply(block.gate, a),
                    let lb = Qwen4ExpRouterGEMV.apply(block.gate, b)
                else { return nil }
                try checkedEval(la, lb)
                if j == 0 { routerCases.append((i, a, b, (la, lb))) }
                var routes = [(la, lb)]
                if i == 0, j == 0 { routes += syntheticLogits() }
                for logits in routes {
                    guard try matches(.direct(frontBaseline), .direct(tailBaseline), banks, a, b, logits)
                    else { return nil }
                    if routes.count == 1 || logits.0 === la {
                        if j == 0 { probeCases.append((i, a, b, logits)) }
                    }
                }
            }
        }
        guard try Qwen4ExpExpertFront.pairedContractionMatches(frontBaseline) else { return nil }

        // 1. Race fused 2-input 8-row RouterGEMV and d35a6f0 applyPair against 2x 4-row RouterGEMV.
        var winningRouter: RouterPlan = .twoLaunches
        var routerDesc = "2x"
        if routerEnabled, blocks.allSatisfy({
            ObjectIdentifier(type(of: $0.gate)) == ObjectIdentifier(Linear.self)
                && $0.gate.bias == nil && $0.gate.weight.dtype == .bfloat16
                && $0.gate.weight.shape == [256, 2048]
        }) {
            let routerCandidates: [(name: String, plan: RouterPlan)] = [
                ("paired", .pairedKernel(makePairedRouterLaunch())),
                ("applyPair", .decodeApplyPair),
            ]
            for (name, cand) in routerCandidates {
                var ok = true
                for c in routerCases {
                    guard let got = routePair(cand, blocks[c.bankIndex].gate, c.a, c.b),
                        try Qwen4ExpExpertFront.matches([c.ref.0, c.ref.1], [got.0, got.1])
                    else {
                        ok = false
                        break
                    }
                }
                guard ok else { continue }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "pair router \(name) vs \(routerDesc)", outputs: 2
                ) { useCand, i in
                    let c = routerCases[i]
                    guard let res = routePair(useCand ? cand : winningRouter, blocks[c.bankIndex].gate, c.a, c.b)
                    else { return [] }
                    return [res.0, res.1]
                }
                if faster {
                    winningRouter = cand
                    routerDesc = name
                }
            }
        }

        // Precompute baseline front & tail references for fast candidate checks.
        var frontRefs = [[MLXArray]]()
        var tailRefs = [(MLXArray, MLXArray)]()
        for c in probeCases {
            guard let fOut = front(.direct(frontBaseline), bankList[c.bankIndex], c.a, c.b, c.logits),
                let tOut = tail(.direct(tailBaseline), bankList[c.bankIndex], fOut)
            else { return nil }
            try checkedEval(fOut + [tOut.0, tOut.1])
            frontRefs.append(fOut)
            tailRefs.append(tOut)
        }

        // 2. Race shared-once / route8 Front candidates against baseline front.
        var winningFront: FrontPlan = .direct(frontBaseline)
        var frontDesc = "front=baseline"
        var frontCandidates: [(name: String, plan: FrontPlan)] = []
        if frontSharedEnabled {
            for g in [4, 8] {
                if let f = Qwen4ExpExpertFront.pairedWindowsSharedLaunch(groupRows: g, indexed: false) {
                    frontCandidates.append(("shared\(g)", .direct(f)))
                }
            }
            if routeOnceEnabled, let route8 = Qwen4ExpExpertFront.pairedRoute8Launch() {
                for g in [4, 8] {
                    if let f = Qwen4ExpExpertFront.pairedWindowsSharedLaunch(groupRows: g, indexed: true) {
                        frontCandidates.append(("routeOnce-shared\(g)", .routeOnce(route: route8, front: f)))
                    }
                }
            }
        }
        for (name, cand) in frontCandidates {
            var ok = true
            for (idx, c) in probeCases.enumerated() {
                guard let got = front(cand, bankList[c.bankIndex], c.a, c.b, c.logits),
                    try Qwen4ExpExpertFront.matches(frontRefs[idx], got)
                else {
                    ok = false
                    break
                }
            }
            if ok, case .direct(let launch) = cand {
                ok = (try? Qwen4ExpExpertFront.pairedContractionMatches(launch)) ?? false
            } else if ok {
                ok = (try? pairedRouteOnceContractionMatches(cand)) ?? false
            }
            guard ok else { continue }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "pair expert front \(name) vs \(frontDesc)", outputs: 5
            ) { useCand, i in
                let c = probeCases[i]
                return front(useCand ? cand : winningFront, bankList[c.bankIndex], c.a, c.b, c.logits) ?? []
            }
            if faster {
                winningFront = cand
                frontDesc = "front=\(name)"
            }
        }

        // 3. Race 2-row & dedup Tail candidates against baseline tail.
        var winningTail: TailPlan = .direct(tailBaseline)
        var tailDesc = "tail=baseline"
        var tailCandidates: [(name: String, plan: TailPlan)] = []
        if tailOptEnabled {
            if let t2 = Qwen4ExpExpertTail.pairedWindows2RowLaunch() {
                tailCandidates.append(("2row", .direct(t2)))
            }
            for r in [2, 4] {
                if let d = Qwen4ExpExpertTail.pairedWindowsDedupLaunches(r: r) {
                    tailCandidates.append(("dedup\(r)", .dedup(compact: d.compact, dedup: d.dedup, combine: d.combine)))
                }
            }
        }
        for (name, cand) in tailCandidates {
            var ok = true
            for (idx, c) in probeCases.enumerated() {
                guard let got = tail(cand, bankList[c.bankIndex], frontRefs[idx]),
                    try Qwen4ExpExpertFront.matches([tailRefs[idx].0, tailRefs[idx].1], [got.0, got.1])
                else {
                    ok = false
                    break
                }
            }
            if ok {
                // Also verify tie & full-overlap cases.
                for logits in syntheticLogits() {
                    guard let fOut = front(.direct(frontBaseline), bankList[0], probeCases[0].a, probeCases[0].b, logits),
                        let ref = tail(.direct(tailBaseline), bankList[0], fOut),
                        let got = tail(cand, bankList[0], fOut),
                        try Qwen4ExpExpertFront.matches([ref.0, ref.1], [got.0, got.1])
                    else {
                        ok = false
                        break
                    }
                }
            }
            guard ok else { continue }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "pair expert tail \(name) vs \(tailDesc)", outputs: 2
            ) { useCand, i in
                guard let res = tail(useCand ? cand : winningTail, bankList[probeCases[i].bankIndex], frontRefs[i])
                else { return [] }
                return [res.0, res.1]
            }
            if faster {
                winningTail = cand
                tailDesc = "tail=\(name)"
            }
        }

        let summary = "bit-exact (router=\(routerDesc), \(frontDesc), \(tailDesc))"
        return (Selection(stream: .default, router: winningRouter, front: winningFront, tail: winningTail), summary)
    }

    private static func pairedRouteOnceContractionMatches(_ plan: FrontPlan) throws -> Bool {
        var values = [Float](repeating: 0, count: 8 * 2048)
        var scores = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x = MLXArray(values).reshaped(2, 4, 2048).asType(.bfloat16)
        let logits = MLXArray(scores).reshaped(2, 4, 256).asType(.bfloat16)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16), bits, gs
            )
        }
        let g = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
        let r = bank([8, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        let a = contiguous(x[0 ..< 1])
        let b = contiguous(x[1 ..< 2])
        let la = contiguous(logits[0 ..< 1]).reshaped(4, 256)
        let lb = contiguous(logits[1 ..< 2]).reshaped(4, 256)
        guard let baseline = Qwen4ExpExpertFront.pairedWindowsLaunch() else { return false }
        var baseIn = [a, b]
        for q in [g, u, l, r] { baseIn += [q.weight, q.scales, q.biases] }
        baseIn += [la, lb]
        let ref = baseline(baseIn)
        guard ref.count == 5, case .routeOnce(let route, let frontLaunch) = plan else { return false }
        let routed = route([la, lb])
        guard routed.count == 2 else { return false }
        var candIn = [a, b]
        for q in [g, u, l, r] { candIn += [q.weight, q.scales, q.biases] }
        candIn.append(routed[0])
        let got = frontLaunch(candIn)
        guard got.count == 3 else { return false }
        return try Qwen4ExpExpertFront.matches(ref, [got[0], got[1], got[2], routed[0], routed[1]])
    }

    /// Scores of eight rows: tied, and four experts shared by every row at
    /// changing ranks beside four of its own.
    private static func syntheticLogits() -> [(MLXArray, MLXArray)] {
        var ties = [Float](repeating: 0, count: 4 * 256)
        ties[0] = 0.001
        var shared = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            for slot in 0 ..< 8 {
                let expert = slot < 4 ? [0, 255, 1, 254][slot] : 8 * t + slot
                shared[t * 256 + expert] = 4 + Float((slot + 3 * t) % 8) * 0.5
            }
        }
        let tie = MLXArray(ties).reshaped(1, 4, 256).asType(.bfloat16)
        let both = MLXArray(shared).reshaped(1, 8, 256).asType(.bfloat16)
        return [(tie, tie), (half(both, 0), half(both, 1))]
    }

    /// One case against the four-row front and tail in use, every output.
    private static func matches(
        _ frontPlan: FrontPlan, _ tailPlan: TailPlan, _ banks: ExpertBanks,
        _ a: MLXArray, _ b: MLXArray, _ logits: (MLXArray, MLXArray)
    ) throws -> Bool {
        guard let joint = front(frontPlan, banks, a, b, logits),
            let combined = tail(tailPlan, banks, joint)
        else { return false }
        var fronts = [Qwen4ExpExpertFront.Output]()
        var tails = [MLXArray]()
        for (x, scores) in [(a, logits.0), (b, logits.1)] {
            let problem = Qwen4ExpExpertFront(
                gate: banks.gate, up: banks.up, gateLogit: banks.gateLogit,
                routed: banks.routed.gateUp, logits: scores.reshaped(1, 4, 256), adjacent: true)
            guard let one = problem.run(problem.method(for: x), x) else { return false }
            let alone = Qwen4ExpExpertTail(shared: banks.down, routed: banks.routed.down, rows: 4)
            guard
                let y = alone.apply(one.swiglu, front: one)
                    ?? Qwen4ExpAffineQMV.tryMoETail(
                        sharedX: one.swiglu, shared: banks.down, routedX: one.routed,
                        indices: one.ids, routed: banks.routed.down, scores: one.scores,
                        gate: one.gateLogit, rows: 4, topK: 8, rowsAdjacent: true)
            else { return false }
            fronts.append(one)
            tails.append(y.reshaped(1, 4, 2048))
        }
        let (p, q) = (fronts[0], fronts[1])
        let reference = [
            concatenated([p.swiglu, q.swiglu], axis: 1),
            concatenated([p.gateLogit, q.gateLogit], axis: 1),
            concatenated([p.routed, q.routed], axis: 0),
            concatenated([p.ids, q.ids], axis: 0),
            concatenated([p.scores, q.scores], axis: 0),
        ]
        return try Qwen4ExpExpertFront.matches(
            reference + tails, joint + [combined.0, combined.1])
    }

    /// Build and replay every layer's compiled trace once, so that no trace is
    /// first built inside a timed paired round. Results are not compared here.
    private static func warmTraces(_ layers: [Qwen4ExpDecoderLayer]) throws -> Bool {
        for (i, layer) in layers.enumerated() {
            for j in 0 ..< 2 {
                let key = MLXRandom.key(UInt64(0x5041_5700 + 8 * i + j))
                let x = MLXRandom.normal([1, 8, 2048], key: key).asType(.bfloat16)
                guard let joint = layer.pairedExperts.run(layer.mlp, half(x, 0), half(x, 1))
                else { continue }
                try checkedEval([joint.0, joint.1])
            }
        }
        return true
    }

    private static func replayMatches(_ layers: [Qwen4ExpDecoderLayer]) throws -> Bool {
        for (i, layer) in layers.enumerated() {
            for j in 0 ..< 2 {  // the second call replays the trace
                let key = MLXRandom.key(UInt64(0x5041_5200 + 8 * i + j))
                let x = MLXRandom.normal([1, 8, 2048], key: key).asType(.bfloat16)
                let (a, b) = (half(x, 0), half(x, 1))
                guard let joint = layer.pairedExperts.run(layer.mlp, a, b),
                    try Qwen4ExpExpertFront.matches(
                        [layer.mlp(a), layer.mlp(b)], [joint.0, joint.1])
                else { return false }
            }
        }
        return true
    }
}

/// A layer's sparse block over two windows, replayed as one compiled trace
/// like the one-window block (`Qwen35SparseMoeBlock.qwen4CompiledDecode`), with
/// that trace's conditions. The trace holds the checkpoint banks as constants.
final class Qwen4ExpPairedBlock: @unchecked Sendable {
    private let lock = NSLock()
    private var compiled: (@Sendable ([MLXArray]) -> [MLXArray])?

    /// Nil where the joint launches are not selected or decline.
    func run(
        _ block: Qwen35SparseMoeBlock, _ first: MLXArray, _ second: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard Qwen4ExpPairExperts.isServed, Qwen4ExpCompiledMoE.isEnabled,
            Qwen4ExpFusions.isEnabled, SwitchGLUSortScope.minimumAssignments == nil,
            !CBv2ForwardShapeObservation.isActive, first.shape == [1, 4, 2048],
            second.shape == first.shape, first.dtype == .bfloat16, second.dtype == .bfloat16
        else { return nil }
        let out = trace(block)([first, second])
        guard out.count == 2 else { return nil }
        Qwen4ExpPairExperts.served += 1
        return (out[0], out[1])
    }

    private func trace(_ block: Qwen35SparseMoeBlock) -> @Sendable ([MLXArray]) -> [MLXArray] {
        lock.withLock {
            if let compiled { return compiled }
            // The layer owns both the block and this trace.
            nonisolated(unsafe) let body = compile(inputs: [], outputs: []) {
                [unowned block] (args: [MLXArray]) -> [MLXArray] in
                Qwen4ExpPairExperts.experts(block, args[0], args[1]).map { [$0.0, $0.1] } ?? []
            }
            let run: @Sendable ([MLXArray]) -> [MLXArray] = { body($0) }
            compiled = run
            return run
        }
    }
}
