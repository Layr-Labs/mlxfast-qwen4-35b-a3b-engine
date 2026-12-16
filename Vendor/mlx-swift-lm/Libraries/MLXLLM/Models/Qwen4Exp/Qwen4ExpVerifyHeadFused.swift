// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// T2-FUSED-TARGET-HEAD-TOP2: the `qwen4_moe` target head of an MTP
// verify window (2 ... 8 rows) fused with the reserved-slot mask, the
// per-row non-finite flag and the exact top-2, so the [rows, 248,320] bf16
// logits are never written to memory or read back.
//
// Kill switch: DARKBLOOM_QWEN4_VERIFY_HEAD_FUSED=0 (also false/no/off).
// Tuning (studio A/B only; every value is self-checked):
//   DARKBLOOM_QWEN4_VERIFY_HEAD_FUSED_SG  = SIMD groups per threadgroup {2,4,8}, default 8
//   DARKBLOOM_QWEN4_VERIFY_HEAD_FUSED_TPG = output tiles per threadgroup {1,2,4,8}, default 2

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

final class Qwen4ExpVerifyHeadFused: @unchecked Sendable {
    static let environmentKey = "DARKBLOOM_QWEN4_VERIFY_HEAD_FUSED"
    static let simdgroupsEnvironmentKey = "DARKBLOOM_QWEN4_VERIFY_HEAD_FUSED_SG"
    static let tilesEnvironmentKey = "DARKBLOOM_QWEN4_VERIFY_HEAD_FUSED_TPG"

    /// `environmentKey` as this process started with it (off unless set to 1).
    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        // OFF by default: 547322bc, which carries it, measured slower than b0628428 on the judge.
        return !["0", "false", "no", "off"].contains(raw ?? "0")
    }()

    /// SIMD groups per threadgroup of the fused head (each owns `R` output rows
    /// per tile, exactly as one SIMD group of the stock tile).
    static let simdgroups: Int = {
        let value = Int(Qwen4ExpEnvironment.snapshot[simdgroupsEnvironmentKey] ?? "") ?? 8
        return [2, 4, 8].contains(value) ? value : 8
    }()

    /// Output tiles (of `simdgroups * R` rows) each threadgroup walks, strided
    /// by the threadgroup count so concurrently resident threadgroups stream
    /// neighbouring rows (the stock tile's DRAM order).
    static let tilesPerGroup: Int = {
        let value = Int(Qwen4ExpEnvironment.snapshot[tilesEnvironmentKey] ?? "") ?? 2
        return [1, 2, 4, 8].contains(value) ? value : 2
    }()

    static let finalizeThreads = 512
    static let simdWidth = 32

    struct Bank {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let bits: Int
        let groupSize: Int
        let inputDim: Int
        let outputDim: Int
        let packs: Int
    }

    struct Result {
        let ids: MLXArray  // [rows, 2] int32
        let values: MLXArray  // [rows, 2] float32
        let nonFinite: MLXArray  // [rows] int32
        let logits: MLXArray?  // [rows, N] compute dtype, self-check (emit) only
    }

    private struct Pending {
        let rows: Int
        let maskMode: Int
        let result: Result
    }

    private let lock = NSLock()
    private var bank: Bank?
    private var verdicts: [Int: Bool] = [:]
    private var scopeGeneration: UInt64 = 0
    private var scopeOpen = false
    private var pending: Pending?
    private var armed = false

    init() {}

    /// True once load-time self-check passed for at least one verify width.
    var isAvailable: Bool {
        Self.enabledInProcess && lock.withLock { bank != nil && verdicts.values.contains(true) }
    }

    // MARK: Bank and geometry

    /// The served head's packed bank when it is the shape the fused kernel
    /// takes (affine 6-bit g64, K a whole number of two-pack blocks); else nil.
    static func bank(of lmHead: Linear?) -> Bank? {
        guard let quantized = lmHead as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            let biases = quantized.biases,
            quantized.bits == 6, quantized.groupSize == 64,
            quantized.weight.ndim == 2, quantized.scales.ndim == 2,
            biases.shape == quantized.scales.shape,
            quantized.weight.dtype == .uint32,
            quantized.scales.dtype == .bfloat16 || quantized.scales.dtype == .float16,
            biases.dtype == quantized.scales.dtype
        else { return nil }
        let inputDim = quantized.scales.dim(1) * quantized.groupSize
        let outputDim = quantized.weight.dim(0)
        guard quantized.weight.dim(1) == inputDim * quantized.bits / 32,
            quantized.scales.dim(0) == outputDim
        else { return nil }
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: inputDim, outputDim: outputDim, bits: quantized.bits)
        // packFactor(6) == 4: VPT = 8 values per lane, BLOCK = 256.
        let valuesPerThread = 4 * packs
        guard packs == 2, inputDim % (valuesPerThread * simdWidth) == 0,
            quantized.groupSize % valuesPerThread == 0
        else { return nil }
        return Bank(
            weight: quantized.weight, scales: quantized.scales, biases: biases,
            bits: quantized.bits, groupSize: quantized.groupSize, inputDim: inputDim,
            outputDim: outputDim, packs: packs)
    }

    /// The stock head tile's (rows per SIMD group, window rows per threadgroup)
    /// for `rows` vectors, inside the unrolled tile's register envelope and
    /// with one lane per (window row, output row) pair; nil otherwise.
    static func geometry(rows: Int, bank: Bank) -> (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int)? {
        guard
            let geometry = Qwen4ExpTileQMV.geometry(
                rows: rows, inputDim: bank.inputDim, outputDim: bank.outputDim, bits: bank.bits)
        else { return nil }
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        guard r * tc <= 16, tc * 4 * bank.packs <= 80, r * tc <= simdWidth else { return nil }
        return geometry
    }

    /// `cbv2TopTwoAndNonFiniteRows`' MASK_MODE for logits of `dtype`.
    static func maskMode(_ dtype: DType) -> Int {
        switch dtype {
        case .bfloat16: return 1
        case .float16: return 2
        case .float32: return 3
        default: return 0
        }
    }

    // MARK: Launch

    /// The fused head over `rows` flat vectors `x` ([rows, K], compute dtype):
    /// exact top-2 + non-finite per row after the reserved mask. `emit` also
    /// writes the logits (same pipeline: `emit` is a runtime argument).
    static func launch(
        x: MLXArray, rows: Int, bank: Bank,
        geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        maskRange: ClosedRange<Int>, emit: Bool
    ) -> Result? {
        guard let main = fusedHeadKernel, let finalize = fusedHeadFinalizeKernel else { return nil }
        let mode = maskMode(bank.scales.dtype)
        guard mode == 1 || mode == 2 else { return nil }
        let r = geometry.rowsPerSimdgroup
        let tc = geometry.rowsPerThreadgroup
        let sg = simdgroups
        let chunks = (rows + tc - 1) / tc
        let rowsPerTile = sg * r
        let tiles = (bank.outputDim + rowsPerTile - 1) / rowsPerTile
        let groups = (tiles + tilesPerGroup - 1) / tilesPerGroup
        let partials = main(
            [
                x, bank.weight, bank.scales, bank.biases,
                MLXArray(Int32(rows)), MLXArray(Int32(emit ? 1 : 0)),
                MLXArray(Int32(maskRange.lowerBound)), MLXArray(Int32(maskRange.upperBound)),
            ],
            template: [
                ("T", bank.scales.dtype),
                ("BITS", bank.bits),
                ("GS", bank.groupSize),
                ("K_SIZE", bank.inputDim),
                ("N_SIZE", bank.outputDim),
                ("PACKS_PER_THREAD", bank.packs),
                ("ROWS", r),
                ("TOKENS_PER_TG", tc),
                ("PARTIAL", rows % tc == 0 ? 0 : 1),
                ("SIMDGROUPS", sg),
                ("GROUPS", groups),
                ("MASK_MODE", mode),
            ],
            grid: (simdWidth, sg * chunks, groups),
            threadGroup: (simdWidth, sg, 1),
            outputShapes: [
                emit ? [rows, bank.outputDim] : [1],
                [rows, groups, 2], [rows, groups, 2], [rows, groups],
            ],
            outputDTypes: [bank.scales.dtype, .int32, .float32, .int32])
        guard partials.count == 4 else { return nil }
        let outputs = finalize(
            [partials[1], partials[2], partials[3]],
            template: [("GROUPS", groups), ("FT", finalizeThreads)],
            grid: (rows * finalizeThreads, 1, 1),
            threadGroup: (finalizeThreads, 1, 1),
            outputShapes: [[rows, 2], [rows, 2], [rows]],
            outputDTypes: [.int32, .float32, .int32])
        guard outputs.count == 3 else { return nil }
        return Result(
            ids: outputs[0], values: outputs[1], nonFinite: outputs[2],
            logits: emit ? partials[0] : nil)
    }

    // MARK: Load-time self-check

    /// Self-checks every head width (2 ... 8 rows) against `reference` (the
    /// model's stock unmasked head on a `[1, rows, K]` window) followed by the
    /// stock fused top-2 reduction. Call once at model load, outside any
    /// verify scope. Returns (kinds checked, of them failed).
    func preCheck(
        lmHead: Linear?, masksReservedTokens: Bool, multirowHead: Bool,
        reference: (MLXArray) -> MLXArray
    ) -> (checked: Int, failed: Int) {
        guard Self.enabledInProcess, masksReservedTokens, multirowHead,
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_HEAD"] != "0",
            let bank = Self.bank(of: lmHead),
            bank.outputDim == Qwen4ExpReservedTokenMask.vocabularySize
        else { return (0, 0) }
        let start = DispatchTime.now().uptimeNanoseconds
        lock.withLock {
            self.bank = bank
            self.verdicts.removeAll()
        }
        var checked = 0
        var failed = 0
        for rows in 2 ... Qwen4ExpTileQMV.maxRows {
            guard let geometry = Self.geometry(rows: rows, bank: bank) else { continue }
            checked += 1
            let ok = Self.selfCheck(
                rows: rows, bank: bank, geometry: geometry, reference: reference)
            lock.withLock { verdicts[rows] = ok }
            if !ok { failed += 1 }
            Self.log(
                ok
                    ? "self-check ok rows\(rows) r\(geometry.rowsPerSimdgroup)"
                        + " tc\(geometry.rowsPerThreadgroup) sg\(Self.simdgroups) tpg\(Self.tilesPerGroup)"
                    : "self-check MISMATCH rows\(rows): keeps the stock head + top-2")
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        Self.log(
            "load-time self-check: \(checked) kinds, \(checked - failed) ok, \(failed) mismatched, "
                + String(format: "%.0f ms", ms))
        return (checked, failed)
    }

    private static func selfCheck(
        rows: Int, bank: Bank, geometry: (rowsPerSimdgroup: Int, rowsPerThreadgroup: Int),
        reference: (MLXArray) -> MLXArray
    ) -> Bool {
        let k = bank.inputDim
        let n = bank.outputDim
        let dtype = bank.scales.dtype
        let range = Qwen4ExpReservedTokenMask.reservedIDs
        let base = MLXRandom.normal([rows, k], key: MLXRandom.key(UInt64(31_337 + rows)))
        var oneHot = [Float](repeating: 0, count: rows * k)
        for row in 0 ..< rows { oneHot[row * k + (37 + 101 * row) % k] = 1 }
        var nanFlags = [Bool](repeating: false, count: rows * k)
        nanFlags[17] = true  // row 0 only: one NaN row, the others finite
        let probes: [MLXArray] = [
            (base * Float(0.5)).asType(dtype),
            (base * Float(4)).asType(dtype),
            MLXArray.zeros([rows, k], dtype: dtype),  // every logit 0: id-order ties
            MLXArray(oneHot, [rows, k]).asType(dtype),  // s*q+b: many exact ties
            (base * Float(3.0e37)).asType(dtype),  // overflow: inf / NaN mix
            MLX.where(MLXArray(nanFlags, [rows, k]), MLXArray(Float.nan), base * Float(0.5))
                .asType(dtype),
        ]
        for probe in probes {
            let stock = reference(probe.reshaped([1, rows, k]))
            guard stock.ndim == 3, stock.dim(1) == rows, stock.dim(2) == n, stock.dtype == dtype
            else { return false }
            let stockTop = cbv2TopTwoAndNonFiniteRows(stock, maskReservedRange: range)
            guard
                let emitted = launch(
                    x: probe, rows: rows, bank: bank, geometry: geometry, maskRange: range,
                    emit: true),
                let logits = emitted.logits,
                let lean = launch(
                    x: probe, rows: rows, bank: bank, geometry: geometry, maskRange: range,
                    emit: false)
            else { return false }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(
                stock, stockTop.ids, stockTop.values, stockTop.nonFinite, logits, emitted.ids,
                emitted.values, emitted.nonFinite, lean.ids, lean.values, lean.nonFinite)
            guard identical(logits.reshaped([1, rows, n]), stock),
                identical(emitted.ids, stockTop.ids),
                identical(emitted.values, stockTop.values),
                identical(emitted.nonFinite, stockTop.nonFinite),
                identical(lean.ids, emitted.ids),
                identical(lean.values, emitted.values),
                identical(lean.nonFinite, emitted.nonFinite)
            else { return false }
        }
        return true
    }

    /// Bit-for-bit equality (NaN payloads and signed zeros included).
    private static func identical(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.shape == b.shape, a.dtype == b.dtype else { return false }
        let view: DType
        switch a.dtype.size {
        case 2: view = .uint16
        case 4: view = .uint32
        default: return false
        }
        return notEqual(a.view(dtype: view), b.view(dtype: view)).asType(.int32).sum()
            .item(Int.self) == 0
    }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-verify-head-fused] \(message)\n".utf8))
    }

    // MARK: Verify scope (stage in headLogits, take in cbv2MTPTopTwoAndNonFinite)

    /// Opens a deferred-mask verify scope: any earlier staged result is dropped.
    func openScope() -> UInt64 {
        lock.withLock {
            scopeGeneration &+= 1
            scopeOpen = true
            pending = nil
            armed = false
            return scopeGeneration
        }
    }

    /// Closes the scope; a staged result becomes takeable only when the
    /// forward inside the scope returned normally.
    func closeScope(_ generation: UInt64, succeeded: Bool) {
        lock.withLock {
            guard generation == scopeGeneration else {
                pending = nil
                armed = false
                return
            }
            scopeOpen = false
            armed = succeeded && pending != nil
            if !armed { pending = nil }
        }
    }

    /// Called from `headLogits` inside the scope with the head's input
    /// (`[B, W, K]` or `[W, K]`). Builds the fused graph only (lazy); the stock
    /// logits graph stays valid and is simply never evaluated on the fused path.
    func stage(_ headInput: MLXArray) {
        let state: (open: Bool, bank: Bank?) = lock.withLock { (scopeOpen, bank) }
        guard state.open, let bank = state.bank else { return }
        guard headInput.ndim >= 2, headInput.dim(-1) == bank.inputDim else {
            lock.withLock { pending = nil }
            return
        }
        let rows = headInput.size / bank.inputDim
        let ok = lock.withLock { verdicts[rows] == true }
        guard ok, let geometry = Self.geometry(rows: rows, bank: bank) else {
            lock.withLock { pending = nil }
            return
        }
        // Stock head input: `Qwen4ExpAffineQMM.tryMatmul`'s `xCompute`.
        let compute = bank.scales.dtype
        let xCompute = headInput.dtype == compute ? headInput : headInput.asType(compute)
        guard
            let result = Self.launch(
                x: xCompute.reshaped([rows, bank.inputDim]), rows: rows, bank: bank,
                geometry: geometry, maskRange: Qwen4ExpReservedTokenMask.reservedIDs,
                emit: false)
        else {
            lock.withLock { pending = nil }
            return
        }
        lock.withLock {
            pending = Pending(rows: rows, maskMode: Self.maskMode(compute), result: result)
        }
    }

    /// The staged result for the window just verified, consumed once; nil when
    /// none matches (the caller keeps the stock reduction over the logits).
    func take(rows: Int, logitsDType: DType) -> Result? {
        lock.withLock {
            defer {
                pending = nil
                armed = false
            }
            guard armed, let staged = pending, staged.rows == rows,
                staged.maskMode == Self.maskMode(logitsDType)
            else { return nil }
            return staged.result
        }
    }
}

// MARK: - Metal

/// Verbatim from Qwen4ExpAffineQMV.swift (`qwen4AffineQMVHeader`: through
/// `qmv_load_vector`; `qwen4AffineQMVMultiTokenHeader`: whole), and from
/// CBv2TopTwo.swift (`cbv2TopTwoHeader`). Those are internal to MLXLMCommon,
/// so they are copied, not referenced; the load-time self-check catches drift.
private let qwen4VerifyHeadFusedHeader = """
    using namespace metal;

    template <int bits>
    inline constexpr short qmv_pack_factor() {
        return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    }

    template <int bits>
    inline constexpr short qmv_bytes_per_pack() {
        constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
        return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
    }

    template <typename T, int N, int bits>
    inline float qmv_load_vector(const device T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    template <int N, int bits>
    inline void qmv_unpack(const device uint8_t* w, thread float* wf) {
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                wf[4 * i] = ws[i] & 0x000f;
                wf[4 * i + 1] = ws[i] & 0x00f0;
                wf[4 * i + 2] = ws[i] & 0x0f00;
                wf[4 * i + 3] = ws[i] & 0xf000;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const device uint8_t* wb = w + 5 * i;
                thread float* w12 = wf + 12 * i;
                w12[0] = wb[0] & 0x1f;
                w12[1] = wb[0] & 0xe0;
                w12[2] = wb[1] & 0x3;
                w12[3] = wb[1] & 0x7c;
                w12[4] = wb[1] & 0x80;
                w12[5] = wb[2] & 0xf;
                w12[6] = wb[2] & 0xf0;
                w12[7] = wb[3] & 0x1;
                w12[8] = wb[3] & 0x3e;
                w12[9] = wb[3] & 0xc0;
                w12[10] = wb[4] & 0x7;
                w12[11] = wb[4] & 0xf8;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const device uint8_t* wb = w + 3 * i;
                thread float* w6 = wf + 6 * i;
                w6[0] = wb[0] & 0x3f;
                w6[1] = wb[0] & 0xc0;
                w6[2] = wb[1] & 0x0f;
                w6[3] = wb[1] & 0xf0;
                w6[4] = wb[2] & 0x03;
                w6[5] = wb[2] & 0xfc;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) wf[i] = w[i];
        }
    }

    /// Floats `qmv_unpack` writes for N values.
    template <int N, int bits>
    inline constexpr int qmv_unpacked_count() {
        return bits == 5 ? N / 8 * 12 : (bits == 6 ? N / 4 * 6 : N);
    }

    template <int N, int bits>
    inline float qmv_qdot_unpacked(
        const thread float* wf,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * wf[4 * i]
                     + xt[4 * i + 1] * wf[4 * i + 1]
                     + xt[4 * i + 2] * wf[4 * i + 2]
                     + xt[4 * i + 3] * wf[4 * i + 3]);
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const thread float* w12 = wf + 12 * i;
                accum += w12[0] * x8[0];
                accum += w12[1] * x8[1];
                accum += w12[2] * (x8[1] * 256.0f);
                accum += w12[3] * x8[2];
                accum += w12[4] * x8[3];
                accum += w12[5] * (x8[3] * 256.0f);
                accum += w12[6] * x8[4];
                accum += w12[7] * (x8[4] * 256.0f);
                accum += w12[8] * x8[5];
                accum += w12[9] * x8[6];
                accum += w12[10] * (x8[6] * 256.0f);
                accum += w12[11] * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * wf[i];
        }
        return scale * accum + sum * bias;
    }
    struct darkbloom_qwen35_mtp_top2_state {
        float first_value;
        float second_value;
        uint first_id;
        uint second_id;
        uint count;
    };

    inline darkbloom_qwen35_mtp_top2_state darkbloom_qwen35_mtp_top2_empty() {
        darkbloom_qwen35_mtp_top2_state state;
        state.first_value = 0.0f;
        state.second_value = 0.0f;
        state.first_id = 0;
        state.second_id = 0;
        state.count = 0;
        return state;
    }

    inline bool darkbloom_qwen35_mtp_top2_better(
        float candidate_value,
        uint candidate_id,
        float current_value,
        uint current_id
    ) {
        bool candidate_nan = isnan(candidate_value);
        bool current_nan = isnan(current_value);
        if (candidate_nan != current_nan) {
            return !candidate_nan;
        }
        if (candidate_value > current_value) {
            return true;
        }
        if (candidate_value < current_value) {
            return false;
        }
        return candidate_id < current_id;
    }

    inline void darkbloom_qwen35_mtp_top2_insert(
        thread darkbloom_qwen35_mtp_top2_state &state,
        float value,
        uint id
    ) {
        if (state.count > 0 && state.first_id == id) {
            return;
        }
        if (state.count > 1 && state.second_id == id) {
            return;
        }
        if (state.count == 0
            || darkbloom_qwen35_mtp_top2_better(
                value, id, state.first_value, state.first_id)) {
            if (state.count > 0) {
                state.second_value = state.first_value;
                state.second_id = state.first_id;
            }
            state.first_value = value;
            state.first_id = id;
            state.count = min(state.count + 1, 2u);
            return;
        }
        if (state.count == 1
            || darkbloom_qwen35_mtp_top2_better(
                value, id, state.second_value, state.second_id)) {
            state.second_value = value;
            state.second_id = id;
            state.count = 2;
        }
    }
"""

/// The fused head. Per output tile and SIMD group, lines marked STOCK are the
/// `qwen4AffineQMVTileSource` statements (MLXLMCommon/Qwen4ExpTileQMV.swift)
/// unchanged; only the tile index (a strided walk over `GROUPS` threadgroups of
/// `SIMDGROUPS` SIMD groups instead of one tile of 2 per threadgroup) and the
/// epilogue differ. Lane `t * R + row` (< 32) owns the running top-2 and
/// non-finite flag of every (window row t, row-in-SIMD-group `row`) output it
/// sees; the threadgroup merges them per window row into one partial pair.
private let qwen4VerifyHeadFusedSource = """
    constexpr int PF = qmv_pack_factor<BITS>();
    constexpr int BP = qmv_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int WPT = qmv_unpacked_count<VPT, BITS>();
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int R = ROWS;
    constexpr int TC = TOKENS_PER_TG;
    constexpr int SGN = SIMDGROUPS;
    constexpr int BN = SGN * R;
    constexpr int PAIRS = TC * R;
    constexpr int N_TILES = (N_SIZE + BN - 1) / BN;
    static_assert(K_SIZE % BLOCK == 0, "whole blocks only");
    static_assert(PAIRS <= 32, "one lane per (window row, output row) pair");
    constexpr bool N_TAIL = (N_SIZE % BN) != 0;
    const uint tg_group = threadgroup_position_in_grid.z;
    const uint chunk = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int in_vec_size_w = K_SIZE * BP / PF;
    const int in_vec_size_g = K_SIZE / GS;
    const int count = PARTIAL ? min(TC, int(tokens) - int(chunk) * TC) : TC;
    const bool do_emit = int(emit) != 0;
    const int mask_lo_id = int(mask_lo);
    const int mask_hi_id = int(mask_hi);
    // cbv2TopTwoAndNonFiniteRows' fill for MASK_MODE (bf16 / f16 / f32 lowest finite).
    float mask_fill = 0.0f;
    if (MASK_MODE == 1) {
      mask_fill = as_type<float>(0xFF7F0000u);
    } else if (MASK_MODE == 2) {
      mask_fill = -65504.0f;
    } else if (MASK_MODE == 3) {
      mask_fill = -FLT_MAX;
    }
    darkbloom_qwen35_mtp_top2_state best = darkbloom_qwen35_mtp_top2_empty();
    uint nf = 0u;

    for (int n_tile = int(tg_group); n_tile < N_TILES; n_tile += GROUPS) {
      const int out_row = n_tile * BN + int(sg) * R;
      if (N_TAIL && out_row >= N_SIZE) {
        continue;  // uniform per SIMD group; no barrier inside this loop
      }
      const int rows_here = N_TAIL ? min(R, N_SIZE - out_row) : R;               // STOCK
      const device uint8_t* ws = (const device uint8_t*)w                       // STOCK
          + out_row * in_vec_size_w + int(lane) * PPT * BP;
      auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;      // STOCK
      auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;      // STOCK
      const device T* xp = x + int(chunk) * TC * K_SIZE + int(lane) * VPT;      // STOCK
      float result[TC][R];                                                      // STOCK
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < TC; ++t) {
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < R; ++row) result[t][row] = 0.0f;
      }
      for (int k = 0; k < K_SIZE; k += BLOCK) {                                 // STOCK K loop
        float xv[TC][VPT];
        float sums[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          if (!PARTIAL || t < count) {
            sums[t] = qmv_load_vector<T, VPT, BITS>(xp + t * K_SIZE, xv[t]);
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int row = 0; row < R; ++row) {
          if (row < rows_here) {
            float wf[WPT];
            qmv_unpack<VPT, BITS>(ws + row * in_vec_size_w, wf);
            const float s = float(sc[row * in_vec_size_g]);
            const float b = float(bs[row * in_vec_size_g]);
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              if (!PARTIAL || t < count) {
                result[t][row] += qmv_qdot_unpacked<VPT, BITS>(wf, xv[t], s, b, sums[t]);
              }
            }
          }
        }
        ws += BLOCK * BP / PF;
        sc += BLOCK / GS;
        bs += BLOCK / GS;
        xp += BLOCK;
      }
      // Epilogue: the stock rounding T(r), then the stock reduction's per-logit
      // steps (mask, isfinite, top-2 insert) on the lane that owns (t, row).
      float mine = 0.0f;
      int mine_id = 0;
      bool mine_ok = false;
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < TC; ++t) {
        if (!PARTIAL || t < count) {
          _Pragma("clang loop unroll(full)")
          for (int row = 0; row < R; ++row) {
            const int n = out_row + row;
            float r = simd_sum(result[t][row]);                                 // STOCK
            const T rounded = T(r);                                             // STOCK y value
            if (do_emit && lane == 0 && row < rows_here) {
              y[(int(chunk) * TC + t) * N_SIZE + n] = rounded;
            }
            if (lane == uint(t * R + row)) {
              mine = float(rounded);
              mine_id = n;
              mine_ok = row < rows_here;
            }
          }
        }
      }
      if (mine_ok) {
        float v = mine;
        if (MASK_MODE != 0 && mine_id >= mask_lo_id && mine_id <= mask_hi_id) {
          v = mask_fill;
        }
        if (!isfinite(v)) {
          nf = 1u;
        }
        darkbloom_qwen35_mtp_top2_insert(best, v, uint(mine_id));
      }
    }

    threadgroup darkbloom_qwen35_mtp_top2_state tg_best[SGN * PAIRS];
    threadgroup uint tg_nf[SGN * PAIRS];
    if (lane < uint(PAIRS)) {
      tg_best[sg * uint(PAIRS) + lane] = best;
      tg_nf[sg * uint(PAIRS) + lane] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < uint(TC) && (!PARTIAL || int(lane) < count)) {
      const int t = int(lane);
      darkbloom_qwen35_mtp_top2_state merged = darkbloom_qwen35_mtp_top2_empty();
      uint f = 0u;
      for (int s = 0; s < SGN; ++s) {
        for (int row = 0; row < R; ++row) {
          const int slot = s * PAIRS + t * R + row;
          darkbloom_qwen35_mtp_top2_state other = tg_best[slot];
          if (other.count > 0) {
            darkbloom_qwen35_mtp_top2_insert(merged, other.first_value, other.first_id);
          }
          if (other.count > 1) {
            darkbloom_qwen35_mtp_top2_insert(merged, other.second_value, other.second_id);
          }
          f |= tg_nf[slot];
        }
      }
      const uint slot_out = uint(int(chunk) * TC + t) * uint(GROUPS) + tg_group;
      part_ids[2 * slot_out] = merged.count > 0 ? int(merged.first_id) : -1;
      part_ids[2 * slot_out + 1] = merged.count > 1 ? int(merged.second_id) : -1;
      part_vals[2 * slot_out] = merged.count > 0 ? merged.first_value : 0.0f;
      part_vals[2 * slot_out + 1] = merged.count > 1 ? merged.second_value : 0.0f;
      part_nf[slot_out] = int(f);
    }
"""

/// Per window row: merge the `GROUPS` partial pairs and flags (`FT` threads,
/// count-aware, same total order) into `[rows, 2]` ids / values and `[rows]`.
private let qwen4VerifyHeadFusedFinalizeSource = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    darkbloom_qwen35_mtp_top2_state local = darkbloom_qwen35_mtp_top2_empty();
    uint f = 0u;
    for (uint g = lane; g < uint(GROUPS); g += uint(FT)) {
      const uint slot = row * uint(GROUPS) + g;
      const int id0 = part_ids[2 * slot];
      if (id0 >= 0) {
        darkbloom_qwen35_mtp_top2_insert(local, part_vals[2 * slot], uint(id0));
      }
      const int id1 = part_ids[2 * slot + 1];
      if (id1 >= 0) {
        darkbloom_qwen35_mtp_top2_insert(local, part_vals[2 * slot + 1], uint(id1));
      }
      f |= uint(part_nf[slot]);
    }
    threadgroup darkbloom_qwen35_mtp_top2_state scratch[FT];
    threadgroup uint nf_scratch[FT];
    scratch[lane] = local;
    nf_scratch[lane] = f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = uint(FT) / 2; stride > 0; stride >>= 1) {
      if (lane < stride) {
        darkbloom_qwen35_mtp_top2_state merged = scratch[lane];
        darkbloom_qwen35_mtp_top2_state other = scratch[lane + stride];
        if (other.count > 0) {
          darkbloom_qwen35_mtp_top2_insert(merged, other.first_value, other.first_id);
        }
        if (other.count > 1) {
          darkbloom_qwen35_mtp_top2_insert(merged, other.second_value, other.second_id);
        }
        scratch[lane] = merged;
        nf_scratch[lane] |= nf_scratch[lane + stride];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
      top_ids[row * 2] = int(scratch[0].first_id);
      top_ids[row * 2 + 1] = int(scratch[0].second_id);
      top_values[row * 2] = scratch[0].first_value;
      top_values[row * 2 + 1] = scratch[0].second_value;
      non_finite[row] = int(nf_scratch[0] != 0u ? 1u : 0u);
    }
"""

private let fusedHeadKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_verify_head_fused_top2_nf",
    inputNames: ["x", "w", "scales", "biases", "tokens", "emit", "mask_lo", "mask_hi"],
    outputNames: ["y", "part_ids", "part_vals", "part_nf"],
    source: qwen4VerifyHeadFusedSource,
    header: qwen4VerifyHeadFusedHeader,
    ensureRowContiguous: true)

private let fusedHeadFinalizeKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
    name: "qwen4_verify_head_fused_top2_nf_finalize",
    inputNames: ["part_ids", "part_vals", "part_nf"],
    outputNames: ["top_ids", "top_values", "non_finite"],
    source: qwen4VerifyHeadFusedFinalizeSource,
    header: qwen4VerifyHeadFusedHeader,
    ensureRowContiguous: true)
