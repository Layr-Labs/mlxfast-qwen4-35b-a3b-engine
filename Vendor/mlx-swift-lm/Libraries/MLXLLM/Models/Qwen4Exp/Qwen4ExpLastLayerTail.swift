// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon

/// The stepper's long teacher-forced forward (all prompt tokens in one
/// `cbv2Forward`) reads one row of the last layer's output
/// (`Qwen4ExpPromptTailHead`), but the last layer's K/V and every earlier
/// layer's state must cover every row. So only the last layer's routed MoE (the
/// largest block of that layer) narrows: it runs over the last `tailRows` rows,
/// and the rows above them take zeros, so every later op (the injection, the
/// final mixer) keeps its full-window shape, kernels and tiles, and the kept
/// rows keep their bits. The zero rows are never read.
///
/// Exact where each kept row's MoE bits do not depend on the other rows of the
/// window. The expert GEMMs are row-independent per sorted row inside one
/// kernel family, so `tailRows` keeps at least the sorted rows MLX's NAX
/// kernels take (1024 assignments), and the claim is checked on this GPU at
/// model load with the real last-layer weights (`preCheck`, random windows:
/// the kept rows of a full window against the tail alone, bit for bit); a miss
/// leaves the feature off. Kill: DARKBLOOM_QWEN4_LAST_LAYER_TAIL=0.
enum Qwen4ExpLastLayerTail {
    static let tailRows = 128
    static let minimumWidth = 256

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_LAST_LAYER_ATTN_TAIL`: extend last-layer prompt tail
    /// narrowing from `routedMLP` backward through `mlp_hc`, `o_proj`, gate,
    /// SDPA (last 128-query block), and (when bitwise verified) `q_proj` while
    /// preserving full K/V and index-key writes. Unset/`1`: on; `0/off/false/no`:
    /// keep Shot 6's `routedMLP`-only tail. Read once.
    static let attnTailEnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAST_LAYER_ATTN_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    enum AttentionTailMode: Int, Sendable {
        case off = 0
        case sdpaOnly = 1
        case qProjAndSDPAOnly = 2
        case sdpaOnward = 3
        case qProjOnward = 4

        var narrowsQProj: Bool {
            self == .qProjOnward || self == .qProjAndSDPAOnly
        }

        var padsBeforeOutProj: Bool {
            self == .sdpaOnly || self == .qProjAndSDPAOnly
        }

        var narrowsPostAttention: Bool {
            self == .sdpaOnward || self == .qProjOnward
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    nonisolated(unsafe) private static var mixOK = false
    nonisolated(unsafe) private static var verifiedAttnMode: AttentionTailMode = .off
    static var mixVerified: Bool { lock.withLock { mixOK } }
    static var currentAttentionTailMode: AttentionTailMode {
        lock.withLock { verifiedAttnMode }
    }

    /// Rows to keep for a forward of `width` rows, or 0.
    static func rows(width: Int, batch: Int) -> Int {
        guard enabledInProcess, batch == 1, width >= minimumWidth,
            CBv2CertifiedTokenRequest.current == nil,
            lock.withLock({ verified })
        else { return 0 }
        return tailRows
    }

    /// Verified attention-tail mode for a prompt forward of `width` rows.
    static func attentionTailMode(width: Int, batch: Int) -> AttentionTailMode {
        guard attnTailEnabledInProcess, enabledInProcess, batch == 1,
            width >= minimumWidth, width > tailRows, width % tailRows == 0,
            CBv2CertifiedTokenRequest.current == nil,
            Qwen4ExpPromptTailHead.enabledInProcess
        else { return .off }
        return lock.withLock {
            let mode = verifiedAttnMode
            guard mode != .off else { return .off }
            if mode.narrowsPostAttention && !(verified && mixOK) {
                return .off
            }
            return mode
        }
    }

    static func moe(_ x: MLXArray, rows: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let length = x.dim(1)
        guard rows > 0, rows < length else { return body(x) }
        let y = body(x[0..., (length - rows)..., 0...])
        let zeros = MLXArray.zeros([x.dim(0), length - rows, y.dim(2)], dtype: y.dtype)
        return concatenated([zeros, y], axis: 1)
    }

    static func preCheck(_ layer: Qwen4ExpDecoderLayer?) {
        guard enabledInProcess, let layer else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let width = 512
        var ok = true
        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(1234 + seed))
            let x = (MLXRandom.normal([1, width, 2048], key: key) * 0.7).asType(.bfloat16)
            let full = layer.routedMLP(x)
            let tailFull = layer.routedMLP(x, tailRows: tailRows)
            let kept = full[0..., (width - tailRows)..., 0...]
            let tail = tailFull[0..., (width - tailRows)..., 0...]
            let same = arrayEqual(kept.view(dtype: .uint16), tail.view(dtype: .uint16))
            if !same.item(Bool.self) {
                ok = false
                break
            }
        }
        lock.withLock { verified = ok }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-last-layer-tail] load-time self-check: \(ok ? "ok" : "mismatched (off)"), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// The final hyper-connection mix of the kept rows against the same rows
    /// inside a full window, bit for bit (random streams, this GPU).
    static func preCheckMixer(_ mixer: Qwen4ExpGatedResidual) {
        guard enabledInProcess else { return }
        let width = 512
        var ok = true
        for seed in 0 ..< 3 {
            let key = MLXRandom.key(UInt64(4321 + seed))
            let h = (MLXRandom.normal([1, width, mixer.hcCount * mixer.hiddenSize], key: key))
                .asType(.bfloat16)
            let full = mixer.mix(h)[0..., (width - tailRows)..., 0...]
            let tail = mixer.mix(h[0..., (width - tailRows)..., 0...])
            if !arrayEqual(full.view(dtype: .uint16), tail.view(dtype: .uint16)).item(Bool.self) {
                ok = false
                break
            }
        }
        lock.withLock { mixOK = ok }
        FileHandle.standardError.write(
            Data("[qwen4-last-layer-tail] final mix self-check: \(ok ? "ok" : "mismatched (off)")\n".utf8))
    }

    /// Bitwise load-time qualification for narrowing the last QSA layer from
    /// `q_proj` onward (preferred) or SDPA onward (fallback) on a real
    /// 512-token paged prompt chunk, checking the COMPLETE kept 128-row
    /// layer-39 output residual (including `routedMLP`, guaranteeing parity
    /// with `4526bd8`'s `split_k` MoE tail!), the full 512-row index sidecars,
    /// and a follow-up decode step against the written paged K/V cache.
    static func preCheckAttentionTail(_ layer: Qwen4ExpDecoderLayer?, layerIndex: Int) {
        guard enabledInProcess, attnTailEnabledInProcess,
            let layer, !layer.isLinear, let attn = layer.selfAttn,
            layer.ple == nil
        else {
            lock.withLock { verifiedAttnMode = .off }
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        let width = 512
        let hcWidth = layer.attnHyperConnection.hcCount * layer.attnHyperConnection.hiddenSize
        let kind = CBv2LayerKind(
            attention: .full,
            headDim: attn.headDim,
            kvHeads: attn.kvHeads,
            queryHeads: attn.attentionHeads,
            modelLayerIndex: layerIndex,
            qwen4IndexerCompressRatio: attn.indexer.compressRatio)
        let config = PagedKVPoolConfig(
            capacityBytes: 8 * 1024 * 1024,
            dtype: .bfloat16,
            maxPrefillChunk: width,
            nominalMaxSequenceLength: width + 16)
        guard let backend = try? PagedKVBackend(layerKinds: [kind], config: config) else {
            lock.withLock { verifiedAttnMode = .off }
            return
        }

        func matches(_ mode: AttentionTailMode) -> Bool {
            for seed in 0 ..< 2 {
                guard
                    let stateRef = try? backend.makeSequenceState(
                        layerKinds: [kind], promptLength: width, maxLength: width + 8),
                    let stateCand = try? backend.makeSequenceState(
                        layerKinds: [kind], promptLength: width, maxLength: width + 8)
                else { return false }
                defer {
                    backend.release(stateRef)
                    backend.release(stateCand)
                }
                guard let rowRef = stateRef.first.flatMap({ $0 }),
                    let rowCand = stateCand.first.flatMap({ $0 }),
                    let cacheRef = backend.makeLayerCaches().first,
                    let cacheCand = backend.makeLayerCaches().first
                else { return false }
                cacheRef.setRows([rowRef])
                cacheCand.setRows([rowCand])

                let key = MLXRandom.key(UInt64(9_810 + seed * 31 + mode.rawValue * 7))
                let hidden = (MLXRandom.normal([1, width, hcWidth], key: key) * 0.5)
                    .asType(.bfloat16)
                let inputIds = MLXArray.zeros([1, width], dtype: .int32)
                let moeRows = lock.withLock({ verified }) ? tailRows : 0
                let refRes = layer.cbv2ForwardDeferred(
                    .hidden(hidden), inputIds: inputIds, modelLayerIndex: layerIndex,
                    attentionCache: cacheRef, recurrentState: [], positionIds: nil,
                    moeTailRows: moeRows, attnTailMode: .off)
                let refFull = layer.materialize(refRes)
                let refTail = refFull[0..., (width - tailRows)..., 0...]

                let candRes = layer.cbv2ForwardDeferred(
                    .hidden(hidden), inputIds: inputIds, modelLayerIndex: layerIndex,
                    attentionCache: cacheCand, recurrentState: [], positionIds: nil,
                    moeTailRows: moeRows, attnTailMode: mode)
                let candFull = layer.materialize(candRes)
                let candTail =
                    candFull.dim(1) == tailRows
                    ? candFull : candFull[0..., (candFull.dim(1) - tailRows)..., 0...]

                // Follow-up 1-token decode probe verifies full 512-row paged K/V parity.
                let probe = (MLXRandom.normal(
                    [1, 1, attn.oProj.weight.dim(0)],
                    key: MLXRandom.key(UInt64(9_900 + seed))) * 0.5).asType(.bfloat16)
                let refDecode = attn.cbv2Forward(probe, cache: cacheRef, positionIds: nil)
                let candDecode = attn.cbv2Forward(probe, cache: cacheCand, positionIds: nil)

                guard candTail.shape == refTail.shape,
                    candTail.dtype == .bfloat16, refTail.dtype == .bfloat16,
                    cacheRef.offset == width + 1, cacheCand.offset == width + 1,
                    let refIdxK = Qwen4ExpIndexCapacity.logicalTokens(
                        cacheRef.qwen4IndexKeys, length: width + 1),
                    let candIdxK = Qwen4ExpIndexCapacity.logicalTokens(
                        cacheCand.qwen4IndexKeys, length: width + 1),
                    let refIdxP = Qwen4ExpIndexCapacity.logicalPositions(
                        cacheRef.qwen4IndexPositionIds, length: width + 1),
                    let candIdxP = Qwen4ExpIndexCapacity.logicalPositions(
                        cacheCand.qwen4IndexPositionIds, length: width + 1)
                else { return false }

                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(refTail, candTail, refDecode, candDecode, refIdxK, candIdxK, refIdxP, candIdxP)

                let tailOK = arrayEqual(
                    refTail.view(dtype: .uint16), candTail.view(dtype: .uint16)).item(Bool.self)
                let decOK = arrayEqual(
                    refDecode.view(dtype: .uint16), candDecode.view(dtype: .uint16)).item(Bool.self)
                let idxKOK = arrayEqual(
                    refIdxK.view(dtype: .uint16), candIdxK.view(dtype: .uint16)).item(Bool.self)
                let idxPOK = arrayEqual(refIdxP, candIdxP).item(Bool.self)
                if !(tailOK && decOK && idxKOK && idxPOK) {
                    return false
                }
            }
            return true
        }

        let canNarrowPostAttn = lock.withLock { verified && mixOK }
        let chosen: AttentionTailMode
        if canNarrowPostAttn && matches(.qProjOnward) {
            chosen = .qProjOnward
        } else if canNarrowPostAttn && matches(.sdpaOnward) {
            chosen = .sdpaOnward
        } else if matches(.qProjAndSDPAOnly) {
            chosen = .qProjAndSDPAOnly
        } else if matches(.sdpaOnly) {
            chosen = .sdpaOnly
        } else {
            chosen = .off
        }
        lock.withLock { verifiedAttnMode = chosen }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let label: String
        switch chosen {
        case .qProjOnward: label = "q_proj+sdpa+o+mlp_hc (ok)"
        case .sdpaOnward: label = "sdpa+o+mlp_hc (ok)"
        case .qProjAndSDPAOnly: label = "q_proj+sdpa+gate (ok)"
        case .sdpaOnly: label = "sdpa+gate (ok)"
        case .off: label = "mismatched (off)"
        }
        let message =
            "[qwen4-last-layer-attn-tail] load-time self-check: \(label), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}
