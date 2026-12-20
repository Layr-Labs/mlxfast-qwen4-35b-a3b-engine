import Cmlx
import Foundation
import MLX

/// Engine-queue owner of one pending forward and, after retirement, host bytes.
final class CBv2AttentionPacketState {
    let configuration: CBv2AttentionPacketConfig
    let metadata: CBv2AttentionMetadataState
    private var pending: CBv2AttentionPacketForward?
    private(set) var reservedBytes = 0
    private(set) var evaluationStatus = "not_selected"
    private(set) var tensors: [String: CBv2AttentionPacketTensor] = [:]

    init(_ configuration: CBv2AttentionPacketConfig) throws {
        self.configuration = configuration
        // The public configuration has already validated these shared bounds.
        let selection = try CBv2AttentionMetadataConfig(
            requestID: configuration.requestID, outputIndex: configuration.outputIndex,
            maximumRecords: 1)
        metadata = CBv2AttentionMetadataState(
            selection, expectedOwners: [configuration.storageLayerIndex])
    }

    func select(requestID: UInt64, outputIndex: Int, batchSize: Int, phase: String)
        -> CBv2AttentionPacketForward? {
        guard let selected = metadata.select(requestID: requestID, outputIndex: outputIndex,
                                            batchSize: batchSize, phase: phase) else { return nil }
        let forward = CBv2AttentionPacketForward(state: self, metadata: selected)
        pending = forward
        evaluationStatus = "pending"
        return forward
    }

    func refuse(_ reason: String) {
        metadata.refuse(reason)
        evaluationStatus = "refused"
    }

    /// Reserve before retaining/copying tensor payloads. FP32 widths bound all
    /// supported native dtypes; this deliberately is not a context-length limit.
    func reserve(queryHeads: Int, kvHeads: Int, headDim: Int, visibleTokens: Int) -> Bool {
        guard queryHeads > 0, kvHeads > 0, headDim > 0, visibleTokens > 0,
            queryHeads % kvHeads == 0, reservedBytes == 0 else {
            refuse("invalid_packet_geometry_or_repeated_owner")
            return false
        }
        var bytes = 0
        for shape in [[2, queryHeads, headDim, 4], [2, kvHeads, headDim, 4],
                      [2, kvHeads, visibleTokens, headDim, 4]] {
            var product = 1
            for dimension in shape {
                let next = product.multipliedReportingOverflow(by: dimension)
                guard !next.overflow else { refuse("packet_byte_budget_exhausted"); return false }
                product = next.partialValue
            }
            let next = bytes.addingReportingOverflow(product)
            guard !next.overflow, next.partialValue <= configuration.maximumBytes else {
                refuse("packet_byte_budget_exhausted")
                return false
            }
            bytes = next.partialValue
        }
        reservedBytes = bytes
        return true
    }

    func takePendingForward() -> CBv2AttentionPacketForward? {
        defer { pending = nil }
        _ = metadata.takePendingForward()
        return pending
    }

    func discardPendingForward() {
        pending?.releaseArrays()
        pending = nil
        metadata.discardPendingForward()
        if evaluationStatus == "pending" { evaluationStatus = "forward_failed" }
    }

    func complete(_ values: [String: CBv2AttentionPacketTensor]) {
        tensors = values
        evaluationStatus = "completed"
    }

    func retireUnconfirmed() {
        if evaluationStatus == "pending" { evaluationStatus = metadata.sampleOutcome }
    }

    func takeSnapshot() -> CBv2AttentionPacketSnapshot {
        defer { tensors.removeAll(keepingCapacity: false) }
        return .init(configuration: configuration, metadata: metadata.takeSnapshot(),
                     evaluationStatus: evaluationStatus, reservedBytes: reservedBytes, tensors: tensors)
    }
}

final class CBv2AttentionPacketForward {
    let state: CBv2AttentionPacketState
    let metadata: CBv2AttentionMetadataForward
    private(set) var arrays: [String: MLXArray] = [:]

    init(state: CBv2AttentionPacketState, metadata: CBv2AttentionMetadataForward) {
        self.state = state
        self.metadata = metadata
    }

    var evaluationTargets: [MLXArray] { Array(arrays.values) }
    func retain(_ values: [String: MLXArray]) { arrays = values }
    func releaseArrays() { arrays.removeAll(keepingCapacity: false) }

    func finish(succeeded: Bool) {
        metadata.finish(succeeded: succeeded)
        if !succeeded { state.discardPendingForward(); releaseArrays() }
        else if arrays.count != 6 { state.refuse("incomplete_attention_packet") }
    }

    /// Called after this step's existing eval fence and normal cost stamp.
    /// asData copies evaluated native bytes into packed host-owned storage.
    func materialize(discarded: Bool) {
        defer { releaseArrays() }
        state.metadata.retire(discarded: discarded)
        guard !discarded, state.metadata.sampleOutcome == "confirmed",
            state.metadata.forwardSucceeded, state.metadata.refusals.isEmpty,
            arrays.count == 6 else { state.retireUnconfirmed(); return }
        // asData(.copy) calls eval internally. Prove every original handle is
        // already available without waiting or scheduling, so the copy cannot
        // evaluate a pending diagnostic graph after the normal step fence.
        for array in arrays.values {
            var available = false
            guard _mlx_array_is_available(&available, array.ctx) == 0, available else {
                state.refuse("packet_tensor_not_available_after_step_fence")
                return
            }
        }
        var result: [String: CBv2AttentionPacketTensor] = [:]
        var bytes = 0
        for (name, array) in arrays {
            let raw = array.asData(access: .copy)
            bytes += raw.data.count
            guard bytes <= state.reservedBytes, raw.data.count == array.nbytes,
                raw.shape == array.shape, raw.dType == array.dtype else {
                state.refuse("materialized_packet_shape_or_budget_mismatch")
                return
            }
            result[name] = .init(dtype: String(describing: raw.dType), shape: raw.shape,
                                 packedStrides: raw.strides, data: raw.data)
        }
        state.complete(result)
    }
}

// CBv2ReadbackSpin.swift
//
// Low-latency host readback. A step's blocking read (`asArray`) of arrays that
// `asyncEval` already scheduled sleeps in `MTLSharedEvent`'s
// `waitUntilSignaledValue` until the GPU signals, and the thread's wake-up
// after the signal lands on every decode step's and MTP round's critical path.
// This polls the arrays' completion events first (`_mlx_array_is_available`:
// the event's `signaledValue`), as qwen4-metal4's `CompletionSync` polls its
// command buffers' status (MIT, github.com/filliptm/qwen4-35b-a3b-metal-inference,
// `src/core/compute_pass.hpp`), and falls back to the blocking read after a
// budget. Scheduling only: the read that follows returns the same values.
//
// `DARKBLOOM_CBV2_READBACK_SPIN_US=<n>`: the spin budget in microseconds
// (default 25,000); `0` keeps the sleeping wait. Read once.
public enum CBv2ReadbackSpin {
    static let environmentKey = "DARKBLOOM_CBV2_READBACK_SPIN_US"

    static func budgetNanos(_ raw: String?) -> UInt64 {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
            let micros = UInt64(raw)
        else { return 25_000_000 }
        return micros &* 1_000
    }

    static let budget = budgetNanos(ProcessInfo.processInfo.environment[environmentKey])

    /// Wide copied rounds outlast `budget`: spin through them instead of a blocking wait.
    /// `DARKBLOOM_QWEN4_WIDE_SPIN_MS` (default 200; 0: `budget`); `..._WIDE_FIRST_SPLIT=0`: off.
    static let wideBudget: UInt64 = {
        let environment = ProcessInfo.processInfo.environment
        guard budget > 0,
            environment["DARKBLOOM_QWEN4_WIDE_FIRST_SPLIT"]?
                .trimmingCharacters(in: .whitespacesAndNewlines) != "0"
        else { return budget }
        let raw = environment["DARKBLOOM_QWEN4_WIDE_SPIN_MS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let millis = raw.flatMap { UInt64($0) } ?? 200
        return max(budget, millis &* 1_000_000)
    }()

    /// Polls until every array of `arrays` is available or `budget` runs out.
    /// Only for arrays `asyncEval` already scheduled (an unscheduled array
    /// never becomes available here: it costs the budget, never a value), on
    /// the thread that owns them.
    public static func spinUntilAvailable(_ arrays: [MLXArray]) {
        spinUntilAvailable(arrays, budget: budget)
    }

    static func spinUntilAvailable(_ arrays: [MLXArray], budget: UInt64) {
        guard budget > 0, !arrays.isEmpty else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var next = 0
        var polls: UInt32 = 0
        while next < arrays.count {
            var available = false
            guard _mlx_array_is_available(&available, arrays[next].ctx) == 0 else { return }
            if available {
                next += 1
                continue
            }
            polls &+= 1
            if polls & 1023 == 0,
                DispatchTime.now().uptimeNanoseconds &- start >= budget
            {
                return
            }
        }
    }
}
