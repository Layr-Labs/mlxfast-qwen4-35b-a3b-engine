// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Target `lm_head` x-prep + high-R tile (`R=8`, fallback `R=4`) for 2...4-row
/// MTP verify windows on `qwen4_moe` (6-bit g64, K=2048, N=248,320).
///
/// The stock `Qwen4ExpTileQMV` (`R=2`) and `R=4` tiles recompute
/// `qmv_load_vector<T, 8, 6>` (bf16->float, power-of-two rescales, and K-block
/// `sum`) inside every SIMD group. Precomputing `xf` (`[W, K]`) and `xs`
/// (`[W, K/8]`) once in a tiny `(32, K/256, W)` prep kernel eliminates that
/// per-weight ALU redundancy (~2.9 ops/weight -> 2 float4 loads) and lets the
/// main kernel run at `ROWS=8` (`BN=16`, 15,520 threadgroups) with half the
/// SIMD groups while keeping every `qmv_unpack`, `qmv_qdot_unpacked`,
/// `simd_sum`, and bf16 cast statement unchanged (`0-ULP`).
///
/// Load-time `preCheck` checks `W = 2, 3, 4` across multiple activation scales
/// bit-for-bit against the 1-row `Qwen4ExpAffineQMV.tryMatmul` route, then runs
/// an interleaved `W=4` load-time timing race (`stockR2` vs verified `xpR8`/`xpR4`)
/// and ONLY enables `HeadXP` if a bit-exact `XP` variant is strictly faster than
/// stock `TileQMV` (`R=2`) on this GPU.
/// `DARKBLOOM_QWEN4_HEAD_XP`: unset/`1` = auto (self-gated `R=8`/`R=4` -> stock);
/// `r8` / `r4` = force `R=8` / `R=4` (still bit-checked); `0/false/no/off` = disabled.
enum Qwen4ExpHeadXP {
    enum Mode {
        case off
        case r4
        case r8
        case auto
    }

    static let mode: Mode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HEAD_XP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "no", "off"].contains(raw) { return .off }
        if raw == "r4" { return .r4 }
        if raw == "r8" { return .r8 }
        return .auto
    }()

    private static let supportedBits = 6
    private static let supportedGroupSize = 64
    private static let supportedInputDim = 2048
    private static let supportedOutputDim = 248_320
    private static let valuesPerThread = 8

    private struct VerdictKey: Hashable {
        let dtype: DType
        let tokens: Int
    }

    private static let verdictLock = NSLock()
    nonisolated(unsafe) private static var verdicts: [VerdictKey: Int] = [:]

    private struct PrepKey: Hashable {
        let dtype: DType
        let kSize: Int
        let tokens: Int
    }

    private struct TileKey: Hashable {
        let dtype: DType
        let groupSize: Int
        let kSize: Int
        let nSize: Int
        let rowsPerSG: Int
        let tokens: Int
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var prepCache: [PrepKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var tileCache: [TileKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static let commonHeader = """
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

        template <typename T>
        inline float xp_load_vector_6(const device T* x, thread float* xt) {
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
            return sum;
        }

        inline void xp_unpack_6(const device uint8_t* w, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                const device uint8_t* wb = w + 3 * i;
                thread float* w6 = wf + 6 * i;
                w6[0] = wb[0] & 0x3f;
                w6[1] = wb[0] & 0xc0;
                w6[2] = wb[1] & 0x0f;
                w6[3] = wb[1] & 0xf0;
                w6[4] = wb[2] & 0x03;
                w6[5] = wb[2] & 0xfc;
            }
        }

        inline float xp_qdot_6(
            const thread float* wf,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
            return scale * accum + sum * bias;
        }
        """

    private static let prepKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_head_xp_prep",
        inputNames: ["x"],
        outputNames: ["xf", "xs"],
        source: """
            constexpr int VPT = 8;
            constexpr int BLOCK = 256;
            uint lane = thread_index_in_simdgroup;
            uint b = threadgroup_position_in_grid.y;
            uint t = threadgroup_position_in_grid.z;
            int col = int(b) * BLOCK + int(lane) * VPT;
            const device T* xp = x + int(t) * K_SIZE + col;
            float xt[VPT];
            float sum = xp_load_vector_6<T>(xp, xt);
            device float4* xfp = (device float4*)(xf + int(t) * K_SIZE + col);
            xfp[0] = float4(xt[0], xt[1], xt[2], xt[3]);
            xfp[1] = float4(xt[4], xt[5], xt[6], xt[7]);
            xs[int(t) * (K_SIZE / VPT) + int(b) * 32 + int(lane)] = sum;
            """,
        header: commonHeader,
        ensureRowContiguous: true)

    private static let tileKernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_head_xp_tile",
        inputNames: ["xf", "xs", "w", "scales", "biases"],
        outputNames: ["y"],
        source: """
            constexpr int PF = 4;
            constexpr int BP = 3;
            constexpr int PPT = 2;
            constexpr int VPT = 8;
            constexpr int WPT = 12;
            constexpr int BLOCK = 256;
            constexpr int SCALE_STEP = GS / VPT;
            constexpr int R = ROWS;
            constexpr int TC = TOKENS_PER_TG;
            constexpr int BN = 2 * R;
            static_assert(K_SIZE % BLOCK == 0, "whole blocks only");
            constexpr bool N_TAIL = (N_SIZE % BN) != 0;
            uint n_tile = threadgroup_position_in_grid.z;
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            int out_row = int(n_tile) * BN + int(sg) * R;
            if (N_TAIL && out_row >= N_SIZE) {
                return;
            }
            const int rows_here = N_TAIL ? min(R, N_SIZE - out_row) : R;
            int in_vec_size_w = K_SIZE * BP / PF;
            int in_vec_size_g = K_SIZE / GS;
            const device uint8_t* ws = (const device uint8_t*)w
                + out_row * in_vec_size_w + int(lane) * PPT * BP;
            auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
            auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
            const device float* xfp = xf + int(lane) * VPT;
            const device float* xsp = xs + int(lane);
            constexpr int SUM_STRIDE = K_SIZE / VPT;
            float result[TC][R];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
                _Pragma("clang loop unroll(full)")
                for (int row = 0; row < R; ++row) result[t][row] = 0.0f;
            }
            for (int k = 0; k < K_SIZE; k += BLOCK) {
                float xv[TC][VPT];
                float sums[TC];
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TC; ++t) {
                    const device float4* xp4 = (const device float4*)(xfp + t * K_SIZE);
                    float4 x0 = xp4[0];
                    float4 x1 = xp4[1];
                    xv[t][0] = x0.x; xv[t][1] = x0.y; xv[t][2] = x0.z; xv[t][3] = x0.w;
                    xv[t][4] = x1.x; xv[t][5] = x1.y; xv[t][6] = x1.z; xv[t][7] = x1.w;
                    sums[t] = xsp[t * SUM_STRIDE];
                }
                _Pragma("clang loop unroll(full)")
                for (int row = 0; row < R; ++row) {
                    if (row < rows_here) {
                        float wf[WPT];
                        xp_unpack_6(ws + row * in_vec_size_w, wf);
                        const float s = float(sc[row * in_vec_size_g]);
                        const float b = float(bs[row * in_vec_size_g]);
                        _Pragma("clang loop unroll(full)")
                        for (int t = 0; t < TC; ++t) {
                            result[t][row] += xp_qdot_6(wf, xv[t], s, b, sums[t]);
                        }
                    }
                }
                ws += BLOCK * BP / PF;
                sc += BLOCK / GS;
                bs += BLOCK / GS;
                xfp += BLOCK;
                xsp += 32;
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
                _Pragma("clang loop unroll(full)")
                for (int row = 0; row < R; ++row) {
                    int n = out_row + row;
                    float r = simd_sum(result[t][row]);
                    if (lane == 0 && row < rows_here) {
                        y[t * N_SIZE + n] = T(r);
                    }
                }
            }
            """,
        header: commonHeader,
        ensureRowContiguous: true)

    private static func preparedPrep(dtype: DType, kSize: Int, tokens: Int)
        -> MLXFast.MLXFastKernel.Launch?
    {
        let key = PrepKey(dtype: dtype, kSize: kSize, tokens: tokens)
        return launchLock.withLock {
            if let hit = prepCache[key] { return hit }
            guard let kernel = prepKernel else { return nil }
            let blocks = kSize / 256
            let built: MLXFast.MLXFastKernel.Launch
            switch tokens {
            case 2:
                built = kernel.prepare(
                    template: [("T", dtype), ("K_SIZE", kSize)],
                    grid: (32, blocks, 2),
                    threadGroup: (32, 1, 1),
                    outputShapes: [[2, kSize], [2, kSize / valuesPerThread]],
                    outputDTypes: [.float32, .float32])
            case 3:
                built = kernel.prepare(
                    template: [("T", dtype), ("K_SIZE", kSize)],
                    grid: (32, blocks, 3),
                    threadGroup: (32, 1, 1),
                    outputShapes: [[3, kSize], [3, kSize / valuesPerThread]],
                    outputDTypes: [.float32, .float32])
            case 4:
                built = kernel.prepare(
                    template: [("T", dtype), ("K_SIZE", kSize)],
                    grid: (32, blocks, 4),
                    threadGroup: (32, 1, 1),
                    outputShapes: [[4, kSize], [4, kSize / valuesPerThread]],
                    outputDTypes: [.float32, .float32])
            default:
                return nil
            }
            if prepCache.count < 16 { prepCache[key] = built }
            return built
        }
    }

    private static func preparedTile(
        dtype: DType, groupSize: Int, kSize: Int, nSize: Int, rowsPerSG: Int, tokens: Int
    ) -> MLXFast.MLXFastKernel.Launch? {
        let key = TileKey(
            dtype: dtype, groupSize: groupSize, kSize: kSize, nSize: nSize,
            rowsPerSG: rowsPerSG, tokens: tokens)
        return launchLock.withLock {
            if let hit = tileCache[key] { return hit }
            guard let kernel = tileKernel else { return nil }
            let bn = 2 * rowsPerSG
            let nTiles = (nSize + bn - 1) / bn
            let built: MLXFast.MLXFastKernel.Launch
            switch (tokens, rowsPerSG) {
            case (2, 8):
                built = kernel.prepare(
                    template: [
                        ("T", dtype), ("GS", groupSize), ("K_SIZE", kSize), ("N_SIZE", nSize),
                        ("ROWS", 8), ("TOKENS_PER_TG", 2),
                    ],
                    grid: (32, 2, nTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: [[2, nSize]],
                    outputDTypes: [dtype])
            case (3, 8):
                built = kernel.prepare(
                    template: [
                        ("T", dtype), ("GS", groupSize), ("K_SIZE", kSize), ("N_SIZE", nSize),
                        ("ROWS", 8), ("TOKENS_PER_TG", 3),
                    ],
                    grid: (32, 2, nTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: [[3, nSize]],
                    outputDTypes: [dtype])
            case (4, 8):
                built = kernel.prepare(
                    template: [
                        ("T", dtype), ("GS", groupSize), ("K_SIZE", kSize), ("N_SIZE", nSize),
                        ("ROWS", 8), ("TOKENS_PER_TG", 4),
                    ],
                    grid: (32, 2, nTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: [[4, nSize]],
                    outputDTypes: [dtype])
            case (2, 4):
                built = kernel.prepare(
                    template: [
                        ("T", dtype), ("GS", groupSize), ("K_SIZE", kSize), ("N_SIZE", nSize),
                        ("ROWS", 4), ("TOKENS_PER_TG", 2),
                    ],
                    grid: (32, 2, nTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: [[2, nSize]],
                    outputDTypes: [dtype])
            case (3, 4):
                built = kernel.prepare(
                    template: [
                        ("T", dtype), ("GS", groupSize), ("K_SIZE", kSize), ("N_SIZE", nSize),
                        ("ROWS", 4), ("TOKENS_PER_TG", 3),
                    ],
                    grid: (32, 2, nTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: [[3, nSize]],
                    outputDTypes: [dtype])
            case (4, 4):
                built = kernel.prepare(
                    template: [
                        ("T", dtype), ("GS", groupSize), ("K_SIZE", kSize), ("N_SIZE", nSize),
                        ("ROWS", 4), ("TOKENS_PER_TG", 4),
                    ],
                    grid: (32, 2, nTiles),
                    threadGroup: (32, 2, 1),
                    outputShapes: [[4, nSize]],
                    outputDTypes: [dtype])
            default:
                return nil
            }
            if tileCache.count < 32 { tileCache[key] = built }
            return built
        }
    }

    private static func launchUnchecked(
        xFlat: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
        groupSize: Int, kSize: Int, nSize: Int, tokens: Int, rowsPerSG: Int
    ) -> MLXArray? {
        let dtype = scales.dtype
        guard let prep = preparedPrep(dtype: dtype, kSize: kSize, tokens: tokens),
            let tile = preparedTile(
                dtype: dtype, groupSize: groupSize, kSize: kSize, nSize: nSize,
                rowsPerSG: rowsPerSG, tokens: tokens)
        else { return nil }
        let prepped = prep([xFlat])
        let out = tile([prepped[0], prepped[1], weight, scales, biases])
        return out[0]
    }

    static func apply(_ lmHead: Linear, _ hidden: MLXArray) -> MLXArray? {
        guard mode != .off,
            Device.defaultDevice().deviceType == .gpu,
            let quantized = lmHead as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            quantized.bits == supportedBits, quantized.groupSize == supportedGroupSize,
            let biases = quantized.biases,
            hidden.ndim >= 2
        else { return nil }
        let dtype = quantized.scales.dtype
        guard dtype == .bfloat16 || dtype == .float16 else { return nil }
        let x = hidden.dtype == dtype ? hidden : hidden.asType(dtype)
        let kSize = quantized.scales.dim(1) * quantized.groupSize
        let nSize = quantized.weight.dim(0)
        guard kSize == supportedInputDim, nSize == supportedOutputDim,
            x.dim(-1) == kSize
        else { return nil }
        let tokens = x.size / kSize
        guard (2 ... 4).contains(tokens) else { return nil }
        let r = verdictLock.withLock { verdicts[VerdictKey(dtype: dtype, tokens: tokens)] } ?? 0
        guard r == 8 || r == 4 else { return nil }
        let flat = x.reshaped(tokens, kSize)
        guard
            let y = launchUnchecked(
                xFlat: flat, weight: quantized.weight, scales: quantized.scales, biases: biases,
                groupSize: quantized.groupSize, kSize: kSize, nSize: nSize,
                tokens: tokens, rowsPerSG: r)
        else { return nil }
        let outShape = Array(x.shape.dropLast()) + [nSize]
        return y.reshaped(outShape)
    }

    static func preCheck(_ lmHead: Linear) {
        guard mode != .off,
            Device.defaultDevice().deviceType == .gpu,
            let quantized = lmHead as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            quantized.bits == supportedBits, quantized.groupSize == supportedGroupSize,
            let biases = quantized.biases
        else { return }
        let dtype = quantized.scales.dtype
        guard dtype == .bfloat16 || dtype == .float16 else { return }
        let kSize = quantized.scales.dim(1) * quantized.groupSize
        let nSize = quantized.weight.dim(0)
        guard kSize == supportedInputDim, nSize == supportedOutputDim else { return }

        let start = DispatchTime.now().uptimeNanoseconds
        let candidateRs: [Int]
        switch mode {
        case .off: return
        case .r4: candidateRs = [4]
        case .r8: candidateRs = [8]
        case .auto: candidateRs = [8, 4]
        }

        // 1. Bit-exact parity check across W = 2, 3, 4 for each candidate R.
        var verifiedByR: [Int: Set<Int>] = [:]
        for r in candidateRs { verifiedByR[r] = [] }
        for tokens in [2, 3, 4] {
            var probes: [(x: MLXArray, ref: MLXArray)] = []
            for (idx, scale) in [Float(0.02), 0.5, 2.0].enumerated() {
                let key = MLXRandom.key(UInt64(9001 + tokens * 17 + idx))
                let x = (MLXRandom.normal([tokens, kSize], key: key) * scale).asType(dtype)
                var rows: [MLXArray] = []
                for row in 0 ..< tokens {
                    guard
                        let r1 = Qwen4ExpAffineQMV.tryMatmul(
                            x: x[row ..< row + 1], weight: quantized.weight,
                            scales: quantized.scales, biases: biases,
                            bits: quantized.bits, groupSize: quantized.groupSize,
                            multiToken: false)
                    else { return }
                    rows.append(r1)
                }
                let ref = concatenated(rows, axis: 0)
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(ref)
                probes.append((x, ref))
            }

            for r in candidateRs {
                var ok = true
                for probe in probes {
                    guard
                        let got = launchUnchecked(
                            xFlat: probe.x, weight: quantized.weight,
                            scales: quantized.scales, biases: biases,
                            groupSize: quantized.groupSize, kSize: kSize, nSize: nSize,
                            tokens: tokens, rowsPerSG: r)
                    else {
                        ok = false
                        break
                    }
                    let eq = arrayEqual(got.view(dtype: .uint16), probe.ref.view(dtype: .uint16))
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    eval(eq)
                    if !eq.item(Bool.self) {
                        ok = false
                        break
                    }
                }
                if ok { verifiedByR[r, default: []].insert(tokens) }
            }
        }

        // 2. Self-gating W=4 load-time race against stock TileQMV (R=2).
        let passingRs = candidateRs.filter { verifiedByR[$0]?.count == 3 }
        var chosenR: Int? = nil
        var timingLine = "no-exact-variant"
        if mode == .r4 || mode == .r8 {
            chosenR = passingRs.first
            timingLine = "forced=\(chosenR.map { "xpR\($0)" } ?? "stockR2")"
        } else if !passingRs.isEmpty {
            let benchX = (MLXRandom.normal([1, 4, kSize], key: MLXRandom.key(4242)) * 0.5)
                .asType(dtype)
            let benchFlat = benchX.reshaped(4, kSize)
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(benchX, benchFlat)

            var candidates: [(name: String, r: Int?, body: () -> MLXArray?)] = [
                (
                    "baseTile", nil,
                    {
                        Qwen4ExpAffineQMM.apply(
                            lmHead, benchX, multiToken: true, multiTokenRows: 2, tile: true)
                    }
                )
            ]
            for r in passingRs {
                candidates.append(
                    (
                        "xpR\(r)", r,
                        {
                            launchUnchecked(
                                xFlat: benchFlat, weight: quantized.weight,
                                scales: quantized.scales, biases: biases,
                                groupSize: quantized.groupSize, kSize: kSize, nSize: nSize,
                                tokens: 4, rowsPerSG: r)
                        }
                    ))
            }

            var bestUs = [Double](repeating: .infinity, count: candidates.count)
            let chain = 3
            for round in 0 ..< 5 {
                for (index, candidate) in candidates.enumerated() {
                    Stream().synchronize()
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    var outs: [MLXArray] = []
                    outs.reserveCapacity(chain)
                    var ok = true
                    for _ in 0 ..< chain {
                        if let y = candidate.body() {
                            outs.append(y)
                        } else {
                            ok = false
                            break
                        }
                    }
                    guard ok else { continue }
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    eval(outs)
                    Stream().synchronize()
                    let us = Double(DispatchTime.now().uptimeNanoseconds - t0) / (1e3 * Double(chain))
                    // Round 0 compiles/warms pipelines.
                    if round > 0 { bestUs[index] = min(bestUs[index], us) }
                }
            }
            let winner = bestUs.indices.min(by: { bestUs[$0] < bestUs[$1] }) ?? 0
            chosenR = candidates[winner].r
            timingLine =
                candidates.indices.map {
                    "\(candidates[$0].name)=\(String(format: "%.1f", bestUs[$0]))us"
                }.joined(separator: " ")
                + " -> serving \(candidates[winner].name)"
        }

        var summary: [String] = []
        for tokens in [2, 3, 4] {
            let activeR: Int
            if let r = chosenR, verifiedByR[r]?.contains(tokens) == true {
                activeR = r
            } else {
                activeR = 0
            }
            verdictLock.withLock { verdicts[VerdictKey(dtype: dtype, tokens: tokens)] = activeR }
            summary.append("W\(tokens)=\(activeR == 0 ? "stock" : "R\(activeR)")")
        }

        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let msg =
            "[qwen4-head-xp] load-time self-check: \(summary.joined(separator: " ")); "
            + "W4 \(timingLine); \(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(msg.utf8))
    }
}
