// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Draft list size per draft depth, and exact rescoring of the best 4-bit
// candidates with the pinned head's own rows. Drafts only: the target
// verifies every draft, so committed tokens and target values are unchanged.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpDraftDepthList {
    private static func env(_ key: String) -> String? {
        ProcessInfo.processInfo.environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// `DARKBLOOM_QWEN4_DRAFT_TAPER=0` keeps 49,152 leading rows at every depth
    /// instead of tapering drafts 2 and 3 to `[49_152, 32_768, 24_576]`.
    static let draftTaperEnabled: Bool = {
        let raw = env("DARKBLOOM_QWEN4_DRAFT_TAPER")?.lowercased() ?? ""
        return !["0", "false", "no", "off"].contains(raw)
    }()

    /// `DARKBLOOM_QWEN4_MTP_LIST_ROWS=a,b,c`: leading 4-bit rows a draft list
    /// scores at drafts 1, 2 and 3 (multiples of 1,024). Default tapers drafts
    /// 2 and 3 (`[49_152, 32_768, 24_576]`) while leaving draft 1 untouched so
    /// the first-draft confidence gate stays calibrated.
    nonisolated(unsafe) static var rows: [Int] = {
        guard let raw = env("DARKBLOOM_QWEN4_MTP_LIST_ROWS") else {
            return draftTaperEnabled ? [49_152, 32_768, 24_576] : [49_152, 49_152, 49_152]
        }
        let values = raw.split(separator: ",").compactMap { Int($0) }
        return values.count == 3 && values.allSatisfy({ $0 >= 1024 && $0 % 1024 == 0 }) ? values : []
    }()

    static var minimumLeading: Int {
        rows.min() ?? 49_152
    }

    /// `DARKBLOOM_QWEN4_MTP_RESCORE_K=<k>`: the draft is the pinned head's
    /// exact argmax over the k best 4-bit candidates (default 0: off, the 4-bit
    /// argmax). The confidence the width gate reads stays the 4-bit one.
    /// `block`: instead the best 4-bit candidate of every 1,024-row block of
    /// the leading rows plus every listed id (no sort), then the exact argmax.
    /// Unset: `moeDefaultRescoreK` for `qwen4_moe` targets, 0 otherwise.
    nonisolated(unsafe) static var rescoreKOverride: Int? = {
        guard let raw = env("DARKBLOOM_QWEN4_MTP_RESCORE_K")?.lowercased() else { return nil }
        if raw == "block" { return blockMode }
        return Int(raw).map { max(0, min($0, 64)) } ?? 0
    }()
    static let blockMode = -1

    /// Exact rescoring of the best 4-bit candidates with the pinned head's
    /// own rows for `qwen4_moe` targets when the environment switch is unset.
    /// Drafts only: the target verifies every draft, so committed tokens and
    /// target values are unchanged.
    static let moeDefaultRescoreK = 16

    static func resolvedRescoreK(modelType: String) -> Int {
        if let override = rescoreKOverride { return override }
        return modelType.hasPrefix("qwen4_moe") ? moeDefaultRescoreK : 0
    }

    /// `DARKBLOOM_QWEN4_MTP_RESCORE_DEPTHS=1,2`: the draft depths rescored
    /// (default all three).
    nonisolated(unsafe) static var rescoreDepths: Set<Int> = {
        guard let raw = env("DARKBLOOM_QWEN4_MTP_RESCORE_DEPTHS") else { return [1, 2, 3] }
        return Set(raw.split(separator: ",").compactMap { Int($0) })
    }()

    static func rescores(depth: Int, modelType: String) -> Int {
        rescoreDepths.contains(depth) ? resolvedRescoreK(modelType: modelType) : 0
    }

    /// `DARKBLOOM_QWEN4_DRAFT_LIST_MAX_IDS=<n>` (or `DARKBLOOM_QWEN4_MTP_LIST_IDS`):
    /// committed ids a list may carry past its leading rows (a multiple of 64;
    /// default 128 with LRU eviction instead of dropping the whole draft list).
    /// Setting `DARKBLOOM_QWEN4_DRAFT_LIST_MAX_IDS=0` restores the legacy 64-id hard cliff.
    static let draftListLRUEnabled: Bool = {
        if let raw = env("DARKBLOOM_QWEN4_DRAFT_LIST_MAX_IDS")?.lowercased(),
            ["0", "false", "no", "off"].contains(raw)
        {
            return false
        }
        let raw = env("DARKBLOOM_QWEN4_DRAFT_LIST_LRU")?.lowercased() ?? ""
        return !["0", "false", "no", "off"].contains(raw)
    }()

    static let maximumIDs: Int = {
        if let raw = env("DARKBLOOM_QWEN4_DRAFT_LIST_MAX_IDS") {
            if ["0", "false", "no", "off"].contains(raw.lowercased()) { return 64 }
            if let value = Int(raw), value >= 64, value % 64 == 0 { return value }
        }
        if let legacy = env("DARKBLOOM_QWEN4_MTP_LIST_IDS").flatMap(Int.init),
            legacy >= 64, legacy % 64 == 0
        {
            return legacy
        }
        return 128
    }()

    static func leading(depth: Int, default fallback: Int) -> Int {
        guard rows.count == 3, (1 ... 3).contains(depth) else { return fallback }
        return rows[depth - 1]
    }

    // Witness: per depth, the leading rows used last and the steps rescored.
    private static let lock = NSLock()
    nonisolated(unsafe) private static var lastLeading = [0, 0, 0]
    nonisolated(unsafe) private static var rescored = [0, 0, 0]
    static func record(depth: Int, leading: Int, rescoredStep: Bool) {
        guard (1 ... 3).contains(depth) else { return }
        lock.withLock {
            lastLeading[depth - 1] = leading
            if rescoredStep { rescored[depth - 1] += 1 }
        }
    }
    public static func snapshot() -> (leading: [Int], rescored: [Int]) {
        lock.withLock { (lastLeading, rescored) }
    }
}

/// One draft list (leading rows plus committed ids past them) per leading size.
final class Qwen4ExpDraftListCache {
    var version = -1
    var prefix: (weight: MLXArray, scales: MLXArray, biases: MLXArray)?
    var rows: (weight: MLXArray, scales: MLXArray, biases: MLXArray, entries: MLXArray)?
    var columns: MLXArray?
    var distinctColumns = 0
    var activeIDs: [Int] = []
    var activeSet: Set<Int> = []
    var exceededCap = false
}

/// The draft rescore's top-k selection in one launch (`rescoredDraft` with
/// `k > 0`): the `k` best 4-bit head-row logits in exactly the order of
/// `argPartition(-row.asType(.float32), kth: k - 1)[0 ..< k]`. On Metal that
/// is MLX's full stable merge sort (`ArgPartition::eval_gpu` -> `gpu_merge_sort`:
/// for 151,680 rows one block sort, seven partition + merge passes and a copy,
/// plus the float32 cast, the negation and the int32 cast around it). The order
/// is value descending, NaN last, equal values (+0 and -0 included) by
/// ascending row. With no `columns`, the same launch also scores those rows
/// with the pinned 6-bit head in the stock 6-bit QMV's terms, order and bf16
/// rounding and returns the first maximum (the first NaN, as MLX's argmax),
/// replacing the three gathers, the QMV, the argmax and the take behind it.
///
/// One threadgroup: every thread's largest key, the k-th largest of those
/// (`L`: at least k rows hold a key >= L, so every top-k row does), every row
/// at or above `L` (at most 512; more falls back to k exact extraction passes),
/// then each candidate's rank by (key, row). Drafts only. Checked bit for bit
/// at load against the stock path on the real draft rows and pinned head
/// (`Qwen4ExpInlineMTPAssistant.prepareDraftTopK`) and on tie, signed-zero,
/// NaN and infinity rows; only checked sizes run. `DARKBLOOM_QWEN4_DRAFT_TOPK=0`
/// keeps the stock path; `DARKBLOOM_QWEN4_DRAFT_TOPK_RESCORE=0` keeps the
/// stock rescore behind the fused selection.
enum Qwen4ExpDraftTopK {
    static let threads = 512
    static let maximumK = 64

    private static func switchOn(_ key: String) -> Bool {
        let raw = (Qwen4ExpEnvironment.snapshot[key] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw)
    }

    static let enabled = switchOn("DARKBLOOM_QWEN4_DRAFT_TOPK")
    static let rescoreEnabled = enabled && switchOn("DARKBLOOM_QWEN4_DRAFT_TOPK_RESCORE")

    /// The rescore's eight 192-byte steps along a head row unrolled, so their reads are issued
    /// together. `DARKBLOOM_QWEN4_DRAFT_TOPK_UNROLL`: unset races it against the loop at load,
    /// `force` takes it after the bit check, `0` keeps the loop.
    private static let unrollMode: String = {
        let raw = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_DRAFT_TOPK_UNROLL"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return raw == "force" ? raw : (["0", "false", "off", "no"].contains(raw) ? "off" : "race")
    }()

    private struct LaunchKey: Hashable {
        let n: Int
        let k: Int
        let rescore: Bool
    }

    private static let lock = NSLock()
    /// Only launches whose load-time check passed.
    nonisolated(unsafe) private static var launches: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var verifiedHead: ObjectIdentifier?
    nonisolated(unsafe) private static var selectHits = 0
    nonisolated(unsafe) private static var rescoreHits = 0

    /// Witness: draft steps that took the fused selection only, and the fused
    /// selection with the fused rescore.
    static func snapshot() -> (select: Int, rescore: Int) {
        lock.withLock { (selectHits, rescoreHits) }
    }

    /// int32 `[k]`, equal to `argPartition(-flat.asType(.float32), kth: k - 1)[0 ..< k]`
    /// as int32; nil where no checked launch applies.
    static func select(_ flat: MLXArray, k: Int) -> MLXArray? {
        guard enabled, flat.ndim == 1, flat.dtype == .bfloat16,
            let launch = lock.withLock({ launches[LaunchKey(n: flat.dim(0), k: k, rescore: false)] }),
            let out = try? withError({ launch([flat]) }), out.count == 1
        else { return nil }
        lock.withLock { selectHits += 1 }
        return out[0]
    }

    /// int32 `[1]`: the stock `rescoredDraft` token for `columns == nil`;
    /// nil where no checked launch applies.
    static func rescored(
        hidden: MLXArray, flat: MLXArray, k: Int, head: QuantizedLinear
    ) -> MLXArray? {
        guard rescoreEnabled, flat.ndim == 1, flat.dtype == .bfloat16,
            hidden.dtype == .bfloat16, hidden.size == 2_048, let biases = head.biases,
            let launch = lock.withLock({
                verifiedHead == ObjectIdentifier(head)
                    ? launches[LaunchKey(n: flat.dim(0), k: k, rescore: true)] : nil
            }),
            let out = try? withError({
                launch([flat, hidden.reshaped([2_048]), head.weight, head.scales, biases])
            }),
            out.count == 3
        else { return nil }
        lock.withLock { rescoreHits += 1 }
        return out[2]
    }

    /// Builds and checks the launches for every size in `sizes`; one stderr line.
    /// - Parameters:
    ///   - logits: the stock head-row logits `[1, 1, n]` for a `[1, 1, 2048]` input.
    ///   - stock: the stock `rescoredDraft` token for an input, its `[1, n]` row and n.
    static func preCheck(
        k: Int, sizes: [Int], head: QuantizedLinear,
        logits: @escaping (MLXArray, Int) -> MLXArray?,
        stock: @escaping (MLXArray, MLXArray, Int) -> MLXArray?
    ) {
        guard enabled else {
            report("off (DARKBLOOM_QWEN4_DRAFT_TOPK=0)")
            return
        }
        guard Device.defaultDevice().deviceType == .gpu, (1 ... maximumK).contains(k) else {
            report("off (k=\(k))")
            return
        }
        let vocab = head.weight.dim(0)
        let headUsable =
            rescoreEnabled && head.bias == nil && head.mode == .affine && head.bits == 6
            && head.groupSize == 64 && head.weight.dtype == .uint32 && head.weight.ndim == 2
            && head.weight.dim(1) == 384 && head.scales.dtype == .bfloat16
            && head.scales.shape == [vocab, 32] && head.biases?.dtype == .bfloat16
            && head.biases?.shape == head.scales.shape
        var verified: [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
        var selected: [Int] = []
        var fused: [Int] = []
        var unrolledSizes: [Int] = []
        for n in Array(Set(sizes)).sorted() where n >= k && n <= vocab && n <= 1 << 20 {
            let selectLaunch = makeLaunch(n: n, k: k, rescore: false, vocab: vocab)
            guard checkSelect(selectLaunch, n: n, k: k, logits: logits) else { continue }
            verified[LaunchKey(n: n, k: k, rescore: false)] = selectLaunch
            selected.append(n)
            guard headUsable else { continue }
            let rescoreLaunch = makeLaunch(n: n, k: k, rescore: true, vocab: vocab)
            if checkRescore(
                rescoreLaunch, n: n, k: k, head: head, logits: logits, stock: stock)
            {
                verified[LaunchKey(n: n, k: k, rescore: true)] = rescoreLaunch
                fused.append(n)
                if unrollMode != "off" {
                    let unrolled = makeLaunch(n: n, k: k, rescore: true, vocab: vocab, unrolled: true)
                    if checkRescore(unrolled, n: n, k: k, head: head, logits: logits, stock: stock),
                        unrollMode == "force"
                            || fasterRescore(unrolled, than: rescoreLaunch, n: n, head: head, logits: logits)
                    {
                        verified[LaunchKey(n: n, k: k, rescore: true)] = unrolled
                        unrolledSizes.append(n)
                    }
                }
            }
        }
        lock.withLock {
            launches = verified
            verifiedHead = fused.isEmpty ? nil : ObjectIdentifier(head)
        }
        report(
            selected.isEmpty
                ? "off (self-check mismatched)"
                : "on (k=\(k) select=\(selected) rescore=\(fused) unrolled=\(unrolledSizes))")
    }

    private static func report(_ state: String) {
        FileHandle.standardError.write(Data("[qwen4-draft-topk] \(state)\n".utf8))
    }

    private static func makeLaunch(
        n: Int, k: Int, rescore: Bool, vocab: Int, unrolled: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch {
        let kernel = MLXFast.metalKernel(
            name: rescore
                ? (unrolled ? "qwen4_draft_topk_rescore_unrolled" : "qwen4_draft_topk_rescore")
                : "qwen4_draft_topk_select",
            inputNames: rescore ? ["row", "x", "head_w", "head_s", "head_b"] : ["row"],
            outputNames: rescore ? ["ids", "scores", "token"] : ["ids"],
            source: source(rescore: rescore, unrolled: unrolled), header: header, ensureRowContiguous: true)
        if rescore {
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("N", n), ("K", k), ("VOCAB", vocab)],
                grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [[k], [k], [1]], outputDTypes: [.int32, .bfloat16, .int32])
        }
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("N", n), ("K", k)],
            grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[k]], outputDTypes: [.int32])
    }

    /// The stock selection, exactly as `rescoredDraft` builds it.
    private static func stockSelection(_ flat: MLXArray, k: Int) -> MLXArray {
        argPartition(-flat.asType(.float32), kth: k - 1)[0 ..< k].asType(.int32)
    }

    /// Rows that stress the order: small and wide tie groups at the k-th value
    /// (inside and past the 512-row candidate store), all equal with mixed
    /// signed zeros, sprinkled NaN and infinities, mostly NaN, all NaN.
    private static func syntheticRows(n: Int) -> [MLXArray] {
        func normal(_ salt: Int) -> MLXArray {
            MLXRandom.normal([n], key: MLXRandom.key(UInt64(0x544B_1000 + salt)))
        }
        let zero = MLXArray(Float(0))
        let levels = MLX.floor(normal(1) * 4) / 4
        let coarse = MLX.floor(normal(2))
        let wide = MLX.floor(normal(3) * 0.5)
        let signedZero = MLX.where(normal(4) .< zero, MLXArray(Float(-0.0)), MLXArray(Float(0.0)))
        var special = normal(5)
        special = MLX.where(normal(6) .> MLXArray(Float(2.3)), MLXArray(Float.nan), special)
        special = MLX.where(normal(7) .> MLXArray(Float(3.0)), MLXArray(Float.infinity), special)
        special = MLX.where(normal(8) .< MLXArray(Float(-3.0)), MLXArray(-Float.infinity), special)
        let mostlyNaN = MLX.where(normal(9) .> MLXArray(Float(-2.5)), MLXArray(Float.nan), normal(10))
        let allNaN = MLX.where(normal(11) .< MLXArray(Float(100)), MLXArray(Float.nan), zero)
        return [levels, coarse, wide, signedZero, special, mostlyNaN, allNaN].map {
            $0.asType(.bfloat16)
        }
    }

    private static func probeInputs(salt: Int, scales: [Float]) -> [MLXArray] {
        scales.enumerated().map { i, scale in
            (MLXRandom.normal([1, 1, 2_048], key: MLXRandom.key(UInt64(salt + i))) * scale)
                .asType(.bfloat16)
        }
    }

    private static func checkSelect(
        _ launch: MLXFast.MLXFastKernel.Launch, n: Int, k: Int,
        logits: @escaping (MLXArray, Int) -> MLXArray?
    ) -> Bool {
        (try? withError { error -> Bool in
            var rows: [MLXArray] = []
            for x in probeInputs(salt: 0x544B_0000, scales: [0.5, 4, 0.02]) {
                guard let l = logits(x, n) else { return false }
                rows.append(l[0..., -1, 0...].reshaped([-1]))
            }
            rows.append(contentsOf: syntheticRows(n: n))
            try error.check()
            for flat in rows {
                let reference = stockSelection(flat, k: k)
                let out = launch([flat])
                guard out.count == 1 else { return false }
                eval(reference, out[0])
                try error.check()
                guard out[0].dtype == .int32, out[0].shape == [k],
                    all(reference .== out[0]).item(Bool.self)
                else { return false }
            }
            return true
        }) ?? false
    }

    private static func checkRescore(
        _ launch: MLXFast.MLXFastKernel.Launch, n: Int, k: Int, head: QuantizedLinear,
        logits: @escaping (MLXArray, Int) -> MLXArray?,
        stock: @escaping (MLXArray, MLXArray, Int) -> MLXArray?
    ) -> Bool {
        guard let biases = head.biases else { return false }
        return (try? withError { error -> Bool in
            var probes = probeInputs(salt: 0x544B_2000, scales: [0.5, 4, 0.02, 1])
            probes.append(MLXArray.zeros([1, 1, 2_048], dtype: .bfloat16))
            var nanValues = [Float](repeating: 0, count: 2_048)
            nanValues[0] = .nan
            probes.append(MLXArray(nanValues, [1, 1, 2_048]).asType(.bfloat16))
            try error.check()
            for x in probes {
                guard let l = logits(x, n) else { return false }
                let row = l[0..., -1, 0...]
                let flat = row.reshaped([-1])
                guard let reference = stock(x, row, n) else { return false }
                let ids = stockSelection(flat, k: k)
                let exact = quantizedMM(
                    x.reshaped([1, -1]), take(head.weight, ids, axis: 0),
                    scales: take(head.scales, ids, axis: 0), biases: take(biases, ids, axis: 0),
                    transpose: true, groupSize: head.groupSize, bits: head.bits, mode: head.mode
                ).reshaped([-1])
                let out = launch([flat, x.reshaped([2_048]), head.weight, head.scales, biases])
                guard out.count == 3 else { return false }
                eval([reference, ids, exact] + out)
                try error.check()
                guard out[0].shape == [k], out[1].shape == [k], out[1].dtype == .bfloat16,
                    out[2].shape == [1], out[2].dtype == .int32, exact.dtype == .bfloat16
                else { return false }
                let sameScores = logicalOr(
                    exact.view(dtype: .uint16) .== out[1].view(dtype: .uint16),
                    logicalAnd(isNaN(exact), isNaN(out[1])))
                guard all(ids .== out[0]).item(Bool.self), all(sameScores).item(Bool.self),
                    reference.reshaped([-1]).asType(.int32).item(Int32.self)
                        == out[2].item(Int32.self)
                else { return false }
            }
            return true
        }) ?? false
    }

    /// Both launches on three probe rows, paired. The selection is the same in both and is most
    /// of the launch, so the margin is small and the trials many.
    private static func fasterRescore(
        _ alternative: MLXFast.MLXFastKernel.Launch, than current: MLXFast.MLXFastKernel.Launch,
        n: Int, head: QuantizedLinear, logits: @escaping (MLXArray, Int) -> MLXArray?
    ) -> Bool {
        guard let biases = head.biases else { return false }
        return (try? withError { error -> Bool in
            var inputs: [[MLXArray]] = []
            for x in probeInputs(salt: 0x544B_3000, scales: [0.5, 1, 2]) {
                guard let l = logits(x, n) else { return false }
                inputs.append([
                    l[0..., -1, 0...].reshaped([-1]), x.reshaped([2_048]), head.weight, head.scales, biases,
                ])
            }
            eval(inputs.flatMap { $0 })
            try error.check()
            return try Qwen4ExpKernelChoice.preferAlternative(
                "draft rescore unrolled n=\(n)", outputs: 1, timeGraphConstruction: false,
                trials: 40, cutoff: 0.995
            ) { alt, i in
                let out = (alt ? alternative : current)(inputs[i])
                return out.count == 3 ? [out[2]] : []
            }
        }) ?? false
    }

    /// Order-preserving key of a bf16 value: NaN 0 (last), +0 and -0 equal.
    private static let header = """
        inline uint qwen4_topk_key(ushort b) {
          const uint u = uint(b), mag = u & 0x7fffu;
          const uint k = (u & 0x8000u) != 0u ? (0x8000u - mag) : (0x8000u + mag);
          return mag > 0x7f80u ? 0u : k;
        }
        """

    /// Behind the selection: the stock 6-bit QMV's terms and order (as the
    /// fused DraftListQMV rescore, `rescoreFusedSource`), then the first maximum.
    private static let rescoreSource = """
        if (sg < 8u) {
          const device T* xp = x + sg * 256u + lane * 8u;
          float sum = 0.0f, xt[8];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 8; i += 4) {
            const float x0 = float(xp[i]), x1 = float(xp[i+1]), x2 = float(xp[i+2]), x3 = float(xp[i+3]);
            sum += x0 + x1 + x2 + x3;
            xt[i] = x0; xt[i+1] = x1 / 64.0f; xt[i+2] = x2 / 16.0f; xt[i+3] = x3 / 4.0f;
          }
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 8; ++i) tg_xt[sg][i][lane] = xt[i];
          tg_sum[sg][lane] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ci = sg; ci < uint(K); ci += NSG) {
          const uint rowi = metal::min(uint(tg_ids[ci]), uint(VOCAB) - 1u);
          const device uint8_t* ws = ((const device uint8_t*)head_w) + size_t(rowi) * 1536u + lane * 6u;
          const device T* sl = head_s + size_t(rowi) * 32u + (lane >> 3);
          const device T* bl = head_b + size_t(rowi) * 32u + (lane >> 3);
          float acc = 0.0f;
          _Pragma("clang loop unroll(disable)")
          for (uint k = 0u; k < 8u; ++k) {
            const device uint16_t* p = (const device uint16_t*)(ws + k * 192u);
            const int a = p[0], b = p[1], c = p[2];
            const float x0 = tg_xt[k][0][lane], x1 = tg_xt[k][1][lane], x2 = tg_xt[k][2][lane], x3 = tg_xt[k][3][lane];
            const float x4 = tg_xt[k][4][lane], x5 = tg_xt[k][5][lane], x6 = tg_xt[k][6][lane], x7 = tg_xt[k][7][lane];
            float accum = 0.0f;
            accum += (a & 0x3f) * x0; accum += (a & 0xc0) * x1; accum += ((a >> 8) & 0x0f) * (x1 * 256.0f);
            accum += ((a >> 8) & 0xf0) * x2; accum += (b & 0x03) * (x2 * 256.0f); accum += (b & 0xfc) * x3;
            accum += ((b >> 8) & 0x3f) * x4; accum += ((b >> 8) & 0xc0) * x5; accum += (c & 0x0f) * (x5 * 256.0f);
            accum += (c & 0xf0) * x6; accum += ((c >> 8) & 0x03) * (x6 * 256.0f); accum += ((c >> 8) & 0xfc) * x7;
            acc += float(sl[k * 4u]) * accum + tg_sum[k][lane] * float(bl[k * 4u]);
          }
          const float score = float(T(simd_sum(acc)));
          if (lane == 0u) { tg_score[ci] = score; scores[ci] = T(score); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          float bv = tg_score[0];
          uint bi = 0u;
          for (uint i = 1u; i < uint(K); ++i) {
            const float v = tg_score[i];
            if ((!metal::isnan(bv) && metal::isnan(v)) || v > bv) { bv = v; bi = i; }
          }
          token[0] = tg_ids[bi];
        }
        """

    private static func source(rescore: Bool, unrolled: Bool) -> String {
        let rescoreSource = unrolled
            ? rescoreSource.replacingOccurrences(of: "unroll(disable)", with: "unroll(full)")
            : rescoreSource
        let rescoreMemory =
            rescore ? "threadgroup float tg_xt[8][8][32], tg_sum[8][32], tg_score[K];" : ""
        return """
            constexpr uint NT = 512u, NSG = 16u, CAP = 512u, PER = 16u;
            threadgroup uint tg_m[NT];
            threadgroup uint tg_ck[CAP];
            threadgroup uint tg_ci[CAP];
            threadgroup uint tg_rk[NSG];
            threadgroup uint tg_ri[NSG];
            threadgroup uint tg_l, tg_pk, tg_pi;
            threadgroup atomic_uint tg_count;
            threadgroup int tg_ids[K];
            \(rescoreMemory)
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * 32u + lane;
            const device ushort* rb = (const device ushort*)row;
            if (tid == 0u) atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
            // 1. Each thread's largest key.
            uint mk = 0u;
            _Pragma("clang loop unroll_count(4)")
            for (uint i = tid; i < uint(N); i += NT) mk = metal::max(mk, qwen4_topk_key(rb[i]));
            tg_m[tid] = mk + 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 2. L: the K-th largest of those (one removal per round), so at
            // least K rows hold a key >= L and every top-K row does.
            if (sg == 0u) {
              uint v[PER];
              _Pragma("clang loop unroll(full)")
              for (uint j = 0u; j < PER; ++j) v[j] = tg_m[j * 32u + lane];
              uint m = 1u;
              for (uint r = 0u; r < uint(K); ++r) {
                uint lm = 0u;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < PER; ++j) lm = metal::max(lm, v[j]);
                m = simd_max(lm);
                const uint who = simd_min(lm == m ? lane : 32u);
                bool done = lane != who;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < PER; ++j) {
                  if (!done && v[j] == m) { v[j] = 0u; done = true; }
                }
              }
              if (lane == 0u) tg_l = m - 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 3. Every row at or above L.
            const uint lk = tg_l;
            _Pragma("clang loop unroll_count(4)")
            for (uint i = tid; i < uint(N); i += NT) {
              const uint kk = qwen4_topk_key(rb[i]);
              if (kk >= lk && atomic_load_explicit(&tg_count, memory_order_relaxed) <= CAP) {
                const uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
                if (slot < CAP) { tg_ck[slot] = kk; tg_ci[slot] = i; }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint cnt = atomic_load_explicit(&tg_count, memory_order_relaxed);
            if (cnt <= CAP) {
              // 4. Rank: key descending, then row ascending (the stable sort's order).
              for (uint c = tid; c < cnt; c += NT) {
                const uint ck = tg_ck[c], ci = tg_ci[c];
                uint rank = 0u;
                for (uint d = 0u; d < cnt; ++d) {
                  const uint dk = tg_ck[d];
                  rank += (dk > ck || (dk == ck && tg_ci[d] < ci)) ? 1u : 0u;
                }
                if (rank < uint(K)) tg_ids[rank] = int(ci);
              }
            } else {
              // 4'. Wider ties than the store: K exact extractions in the same order.
              uint pk = 0u, pi = 0u;
              for (uint r = 0u; r < uint(K); ++r) {
                uint bk = 0u, bi = 0xffffffffu;
                for (uint i = tid; i < uint(N); i += NT) {
                  const uint kk = qwen4_topk_key(rb[i]) + 1u;
                  const bool after = r == 0u || kk < pk || (kk == pk && i > pi);
                  if (after && (kk > bk || (kk == bk && i < bi))) { bk = kk; bi = i; }
                }
                const uint sk = simd_max(bk);
                const uint si = simd_min(bk == sk ? bi : 0xffffffffu);
                if (lane == 0u) { tg_rk[sg] = sk; tg_ri[sg] = si; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                  const uint ga = lane < NSG ? tg_rk[lane] : 0u;
                  const uint gb = lane < NSG ? tg_ri[lane] : 0xffffffffu;
                  const uint gk = simd_max(ga);
                  const uint gi = simd_min(ga == gk ? gb : 0xffffffffu);
                  if (lane == 0u) { tg_ids[r] = int(gi); tg_pk = gk; tg_pi = gi; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pk = tg_pk; pi = tg_pi;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(K)) ids[tid] = tg_ids[tid];
            \(rescore ? rescoreSource : "")
            """
    }
}
