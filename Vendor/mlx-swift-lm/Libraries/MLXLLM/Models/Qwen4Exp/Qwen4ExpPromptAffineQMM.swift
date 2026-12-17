// SPDX-License-Identifier: Apache-2.0 AND MIT
// Uses the existing MLX and oMLX NAX helpers credited in Qwen4ExpHCPrefillNax.swift.
//
// Prompt-width weight-stationary NAX affine-QMM for large 8-bit prompt
// projections. The production 512-row prompt path otherwise streams and
// dequantizes each 8-bit weight bank once per 64-row M tile. This kernel
// selects a 64/128/256-row M tile, stages the dequantized weight tile once
// in threadgroup memory, and double-buffers the next K64 tile while all M-warp
// groups consume the current one.
//
// Arithmetic is the same as MLX quantized_nax / Qwen4ExpHCPrefillNax:
//   T(float(scale) * float(byte) + float(bias))
// then ascending-K 16x32x16 MMA chains, fp32 accumulation, one T rounding at
// the store. Every geometry is qualified bit-for-bit against the current
// production call before it can serve; a mismatch, failed compile/launch or
// non-win keeps the existing path.
//
// Scope is deliberately exact: one-batch 512-row prompt projections only.
// Decode, MTP verify, non-512 chunks, non-NAX GPUs and unsupported layouts
// fall through unchanged.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPromptAffineQMM {
    private static let promptRows = 512

    private struct Bank {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let bits: Int
        let groupSize: Int
        let n: Int
        let k: Int
    }

    private struct GeometryKey: Hashable {
        let bm: Int
        let k: Int
        let n: Int
        let gs: Int
    }

    private struct KernelKey: Hashable {
        let bm: Int
        let k: Int
        let n: Int
        let gs: Int
        let multi: Bool
        let nq: Int
        let nz: Int
        let nb: Int
    }

    private static let lock = NSLock()
    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var verdicts: [GeometryKey: Bool] = [:]
    nonisolated(unsafe) private static var gdnVerdict: Bool?
    nonisolated(unsafe) private static var kernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var launches: [KernelKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data(("[qwen4-prompt-qmm] " + message + "\n").utf8))
    }

    private static func bank(_ linear: Linear) -> Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8,
            [64, 128].contains(q.groupSize), q.globalScale == nil,
            let biases = q.biases
        else { return nil }
        let weight = q.weight
        let scales = q.scales
        guard weight.ndim == 2, weight.dtype == .uint32,
            scales.ndim == 2, scales.dtype == .bfloat16,
            biases.dtype == .bfloat16, biases.shape == scales.shape
        else { return nil }
        let n = weight.dim(0)
        let packed = weight.dim(1)
        let k = packed * 4
        guard n > 0, k > 0, k % 64 == 0, k % q.groupSize == 0,
            scales.shape == [n, k / q.groupSize]
        else { return nil }
        return Bank(
            weight: weight, scales: scales, biases: biases,
            bits: q.bits, groupSize: q.groupSize, n: n, k: k)
    }

    /// Largest M tile that still creates at least 64 CTA-equivalents for
    /// 512 tokens. A second tile on most cores helps keep the
    /// last row groups full because all candidates divide 512.
    private static func chooseBM(n: Int) -> Int? {
        guard n >= 1024, n % 64 == 0 else { return nil }
        let nTiles = n / 64
        for bm in [256, 128, 64] {
            guard promptRows % bm == 0 else { continue }
            if (promptRows / bm) * nTiles >= 64 { return bm }
        }
        return nil
    }

    // MARK: Metal

    private static func source(for key: KernelKey) -> String {
        let loader: String
        if key.multi {
            loader = """
                bi = tid / 2;
                const int bj = (tid % 2) * 32;
                int row = 0;
                const device uint32_t* wbase = wq;
                const device T* sbase = sq;
                const device T* bbase = bq;
                if (n_tile < NQ) {
                    row = n_tile + bi;
                    wbase = wq; sbase = sq; bbase = bq;
                } else if (n_tile < NQ + NZ) {
                    row = n_tile - NQ + bi;
                    wbase = wz; sbase = sz; bbase = bz;
                } else {
                    if (bi < NB) {
                        row = bi;
                        wbase = wb; sbase = sb; bbase = bb;
                    } else {
                        row = bi - NB;
                        wbase = wa; sbase = sa; bbase = ba;
                    }
                }
                wsrc = (const device uint8_t*)wbase
                    + size_t(row) * size_t(K) + size_t(bj);
                ssrc = sbase + size_t(row) * size_t(K / GS);
                bsrc = bbase + size_t(row) * size_t(K / GS);
                wdst = Ws + bi * BKP + bj;
                """
        } else {
            loader = """
                bi = tid / 2;
                const int bj = (tid % 2) * 32;
                const int row = n_tile + bi;
                wsrc = (const device uint8_t*)w
                    + size_t(row) * size_t(K) + size_t(bj);
                ssrc = scales + size_t(row) * size_t(K / GS);
                bsrc = biases + size_t(row) * size_t(K / GS);
                wdst = Ws + bi * BKP + bj;
                """
        }
        let bankConstants: String =
            key.multi
            ? """
                constexpr int NQ = \(key.nq);
                constexpr int NZ = \(key.nz);
                constexpr int NB = \(key.nb);
                """
            : ""
        return """
            constexpr int BM = \(key.bm);
            constexpr int BKP = 64 + 16 / sizeof(T);
            constexpr int TILE = 64 * BKP;
            constexpr int K = \(key.k);
            constexpr int GS = \(key.gs);
            constexpr int N = \(key.n);
            constexpr int KSTEPS = K / 64;
            \(bankConstants)

            const int tid = int(thread_index_in_threadgroup);
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int n_tile = int(threadgroup_position_in_grid.y) * 64;
            const int m_tile = int(threadgroup_position_in_grid.x) * BM;
            const int tm = int(sg / 2u) * 32;
            const int tn = int(sg % 2u) * 32;
            const short2 fc = hcn_frag_coord(ushort(lane));

            threadgroup T Ws[2 * TILE];
            int bi = 0;
            const device uint8_t* wsrc = (const device uint8_t*)x;
            const device T* ssrc = x;
            const device T* bsrc = x;
            threadgroup T* wdst = Ws;
            if (tid < 128) {
                \(loader)
            }

            hcn_acc C[2][2] = {
                {hcn_acc(0), hcn_acc(0)},
                {hcn_acc(0), hcn_acc(0)}
            };
            const device T* xa = x + size_t(m_tile + tm) * size_t(K);

            if (tid < 128) {
                hcn_load_w<T, 8>(wsrc, ssrc[0], bsrc[0], wdst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int step = 0; step < KSTEPS; ++step) {
                const int slot = step & 1;
                if (step + 1 < KSTEPS && tid < 128) {
                    const int nk = (step + 1) * 64;
                    hcn_load_w<T, 8>(
                        wsrc + nk, ssrc[nk / GS], bsrc[nk / GS],
                        wdst + (slot ^ 1) * TILE);
                }
                const threadgroup T* wt = Ws + slot * TILE + tn * BKP;
                const int k0 = step * 64;
                for (short kk1 = 0; kk1 < 64; kk1 += 32) {
                    vec<T, 8> A[2][2];
                    vec<T, 8> B[2][2];
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 2; ++j) {
                            A[i][j] = hcn_load_a<T, true>(
                                xa + (i * 16) * K + k0 + kk1 + j * 16,
                                K, fc, 32);
                            B[i][j] = hcn_load_b<T, BKP>(
                                wt + (i * 16) * BKP + kk1 + j * 16, fc);
                        }
                    }
                    for (short mm = 0; mm < 2; ++mm) {
                        for (short kk = 0; kk < 2; ++kk) {
                            hcn_mma<T>(
                                C[mm][0], C[mm][1],
                                A[mm][kk], B[0][kk], B[1][kk]);
                        }
                    }
                }
                if (step + 1 < KSTEPS) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            for (short mm = 0; mm < 2; ++mm) {
                for (short r = 0; r < 2; ++r) {
                    const int out_row =
                        m_tile + tm + mm * 16 + int(fc.y) + r * 8;
                    for (short nn = 0; nn < 2; ++nn) {
                        const int col_base =
                            n_tile + tn + nn * 16 + int(fc.x);
                        for (short c = 0; c < 4; ++c) {
                            const int col = col_base + c;
                            y[size_t(out_row) * size_t(N) + size_t(col)] =
                                static_cast<T>(C[mm][nn][r * 4 + c]);
                        }
                    }
                }
            }
            """
    }

    private static func metal(_ key: KernelKey) -> MLXFast.MLXFastKernel {
        kernelLock.lock()
        defer { kernelLock.unlock() }
        if let hit = kernels[key] { return hit }
        let inputNames =
            key.multi
            ? [
                "x", "wq", "sq", "bq", "wz", "sz", "bz",
                "wb", "sb", "bb", "wa", "sa", "ba",
            ]
            : ["x", "w", "scales", "biases"]
        let name =
            "qwen4_prompt_qmm8_" + (key.multi ? "gdn" : "dense")
            + "_bm\(key.bm)_k\(key.k)_gs\(key.gs)_n\(key.n)"
            + (key.multi ? "_nq\(key.nq)_nz\(key.nz)_nb\(key.nb)" : "")
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: inputNames,
            outputNames: ["y"],
            source: source(for: key),
            header: Qwen4ExpHCPrefillNax.header,
            ensureRowContiguous: true)
        kernels[key] = built
        return built
    }

    private static func prepared(_ key: KernelKey) -> MLXFast.MLXFastKernel.Launch {
        lock.lock()
        defer { lock.unlock() }
        if let hit = launches[key] { return hit }
        let threads = key.bm * 2 // (BM/32) * 2 N-groups * 32 lanes
        let mTiles = promptRows / key.bm
        let nTiles = key.n / 64
        let launch = metal(key).prepare(
            template: [("T", DType.bfloat16)],
            grid: (mTiles * threads, nTiles, 1),
            threadGroup: (threads, 1, 1),
            outputShapes: [[1, promptRows, key.n]],
            outputDTypes: [.bfloat16])
        launches[key] = launch
        return launch
    }

    private static func launchGeneric(
        _ bank: Bank, _ x: MLXArray, bm: Int
    ) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(1) == promptRows,
            x.dtype == .bfloat16, x.dim(2) == bank.k
        else { return nil }
        let key = KernelKey(
            bm: bm, k: bank.k, n: bank.n, gs: bank.groupSize,
            multi: false, nq: 0, nz: 0, nb: 0)
        let out = prepared(key)(
            [x, bank.weight, bank.scales, bank.biases])
        guard out.count == 1, out[0].shape == [1, promptRows, bank.n],
            out[0].dtype == .bfloat16
        else { return nil }
        return out[0]
    }

    /// Active production entry. Returns nil unless the exact 512-row prompt
    /// geometry was load-qualified and wins the balanced timing comparison.
    static func apply(_ linear: Linear, _ x: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(1) == promptRows,
            x.dtype == .bfloat16,
            let bank = bank(linear), x.dim(2) == bank.k,
            let bm = chooseBM(n: bank.n)
        else { return nil }
        let key = GeometryKey(
            bm: bm, k: bank.k, n: bank.n, gs: bank.groupSize)
        guard lock.withLock({ verdicts[key] == true }) else { return nil }
        return launchGeneric(bank, x, bm: bm)
    }

    // MARK: GDN fused input projection

    private static func launchGDN(
        _ gdn: Qwen35GatedDeltaNet,
        _ x: MLXArray,
        _ bq: Bank, _ bz: Bank, _ bb: Bank, _ ba: Bank,
        bm: Int, qkvDim: Int, zDim: Int, bDim: Int
    ) -> (qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray)? {
        let total = qkvDim + zDim + 2 * bDim
        guard x.ndim == 3, x.dim(0) == 1, x.dim(1) == promptRows,
            x.dtype == .bfloat16, x.dim(2) == gdn.hiddenSize
        else { return nil }
        let key = KernelKey(
            bm: bm, k: gdn.hiddenSize, n: total, gs: 64,
            multi: true, nq: qkvDim, nz: zDim, nb: bDim)
        let out = prepared(key)(
            [
                x,
                bq.weight, bq.scales, bq.biases,
                bz.weight, bz.scales, bz.biases,
                bb.weight, bb.scales, bb.biases,
                ba.weight, ba.scales, ba.biases,
            ])
        guard out.count == 1, out[0].shape == [1, promptRows, total],
            out[0].dtype == .bfloat16
        else { return nil }
        let fused = out[0]
        return (
            fused[0..., 0..., 0 ..< qkvDim],
            fused[0..., 0..., qkvDim ..< (qkvDim + zDim)]
                .reshaped(1, promptRows, gdn.numVHeads, gdn.headVDim),
            fused[0..., 0..., (qkvDim + zDim) ..< (qkvDim + zDim + bDim)],
            fused[0..., 0..., (qkvDim + zDim + bDim) ..< total]
        )
    }

    private static func gdnBanks(_ gdn: Qwen35GatedDeltaNet)
        -> (
            bq: Bank, bz: Bank, bb: Bank, ba: Bank,
            qkvDim: Int, zDim: Int, bDim: Int, total: Int
        )?
    {
        guard gdn.qkNormalization == .qwen4L2, gdn.numVHeads == 32,
            let bq = bank(gdn.inProjQKV), let bz = bank(gdn.inProjZ),
            let bb = bank(gdn.inProjB), let ba = bank(gdn.inProjA),
            bq.groupSize == 64, bz.groupSize == 64,
            bb.groupSize == 64, ba.groupSize == 64,
            bq.k == gdn.hiddenSize, bz.k == gdn.hiddenSize,
            bb.k == gdn.hiddenSize, ba.k == gdn.hiddenSize
        else { return nil }
        let qkvDim = 2 * gdn.keyDim + gdn.valueDim
        let zDim = gdn.valueDim
        let bDim = gdn.numVHeads
        let total = qkvDim + zDim + 2 * bDim
        guard qkvDim % 64 == 0, zDim % 64 == 0, 2 * bDim == 64,
            total % 64 == 0,
            bq.n == qkvDim, bz.n == zDim, bb.n == bDim, ba.n == bDim
        else { return nil }
        return (bq, bz, bb, ba, qkvDim, zDim, bDim, total)
    }

    static func gdnProject(
        _ gdn: Qwen35GatedDeltaNet, _ inputs: MLXArray, B: Int, S: Int
    ) -> (qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray) {
        guard B == 1, S == promptRows,
            lock.withLock({ gdnVerdict == true }),
            let banks = gdnBanks(gdn),
            let bm = chooseBM(n: banks.total),
            let out = launchGDN(
                gdn, inputs, banks.bq, banks.bz, banks.bb, banks.ba,
                bm: bm, qkvDim: banks.qkvDim, zDim: banks.zDim,
                bDim: banks.bDim)
        else {
            return gdn.projectInputs(inputs, B: B, S: S)
        }
        return out
    }

    // MARK: Load-time qualification

    private static func precheckLinear(_ linear: Linear, _ role: String) {
        guard let bank = bank(linear), bank.n >= 1024, bank.n % 64 == 0,
            let bm = chooseBM(n: bank.n)
        else { return }
        let key = GeometryKey(
            bm: bm, k: bank.k, n: bank.n, gs: bank.groupSize)
        if lock.withLock({ verdicts[key] != nil }) { return }

        let ok = (try? withError { error -> Bool in
            let scales: [Float] = [0.5, 2.0, 0.05]
            var samples: [MLXArray] = []
            samples.reserveCapacity(scales.count)
            for (i, scale) in scales.enumerated() {
                let x = (MLXRandom.normal(
                    [1, promptRows, bank.k],
                    key: MLXRandom.key(UInt64(0x51A4_0000 + i))) * scale)
                    .asType(.bfloat16)
                samples.append(x)
            }
            for x in samples {
                guard let got = launchGeneric(bank, x, bm: bm) else {
                    return false
                }
                let want = Qwen4ExpAffineQMM.apply(linear, x)
                guard got.shape == want.shape, got.dtype == .bfloat16,
                    want.dtype == .bfloat16
                else { return false }
                let same = arrayEqual(
                    got.view(dtype: .uint16), want.view(dtype: .uint16))
                try error.check()
                try checkedEval(same)
                guard same.item(Bool.self) else { return false }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "prompt affine8 \(role) BM\(bm) K\(bank.k) N\(bank.n) GS\(bank.groupSize)",
                outputs: 1
            ) { alternative, i in
                if alternative {
                    return launchGeneric(bank, samples[i], bm: bm)
                        .map { [$0] } ?? []
                }
                return [Qwen4ExpAffineQMM.apply(linear, samples[i])]
            }
            try error.check()
            return faster
        }) ?? false

        lock.withLock { verdicts[key] = ok }
        log(
            "\(role) BM\(bm) K\(bank.k) N\(bank.n) GS\(bank.groupSize): "
                + (ok ? "matched and selected" : "kept production path"))
    }

    private static func precheckGDN(_ gdn: Qwen35GatedDeltaNet) {
        _ = gdn.prepareFusedInputProjection()
        guard let banks = gdnBanks(gdn),
            let bm = chooseBM(n: banks.total)
        else {
            lock.withLock { gdnVerdict = false }
            return
        }
        if lock.withLock({ gdnVerdict != nil }) { return }

        let ok = (try? withError { error -> Bool in
            let scales: [Float] = [0.5, 2.0, 0.05]
            var samples: [MLXArray] = []
            samples.reserveCapacity(scales.count)
            for (i, scale) in scales.enumerated() {
                let x = (MLXRandom.normal(
                    [1, promptRows, gdn.hiddenSize],
                    key: MLXRandom.key(UInt64(0x51A5_0000 + i))) * scale)
                    .asType(.bfloat16)
                samples.append(x)
            }
            for x in samples {
                guard let got = launchGDN(
                    gdn, x, banks.bq, banks.bz, banks.bb, banks.ba,
                    bm: bm, qkvDim: banks.qkvDim, zDim: banks.zDim,
                    bDim: banks.bDim)
                else { return false }
                let want = gdn.projectInputs(x, B: 1, S: promptRows)
                guard try Qwen4ExpGDNPrefill.sameBits(
                    [got.qkv, got.z, got.b, got.a],
                    [want.qkv, want.z, want.b, want.a])
                else { return false }
                try error.check()
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "prompt affine8 GDN fused BM\(bm) K\(gdn.hiddenSize) N\(banks.total)",
                outputs: 4
            ) { alternative, i in
                if alternative {
                    guard let out = launchGDN(
                        gdn, samples[i], banks.bq, banks.bz,
                        banks.bb, banks.ba, bm: bm,
                        qkvDim: banks.qkvDim, zDim: banks.zDim,
                        bDim: banks.bDim)
                    else { return [] }
                    return [out.qkv, out.z, out.b, out.a]
                }
                let out = gdn.projectInputs(
                    samples[i], B: 1, S: promptRows)
                return [out.qkv, out.z, out.b, out.a]
            }
            try error.check()
            return faster
        }) ?? false

        lock.withLock { gdnVerdict = ok }
        log(
            "GDN fused BM\(bm) K\(gdn.hiddenSize) N\(banks.total): "
                + (ok ? "matched and selected" : "kept production path"))
    }

    /// Called from `Qwen4ExpTextModel.prepare()` after weights are final.
    static func preCheck(_ layers: [Qwen4ExpDecoderLayer]) {
        guard Qwen4ExpHCPrefillNax.isEnabled(), Qwen4ExpHCPrefillNax.available,
            Device.defaultDevice().deviceType == .gpu
        else { return }

        if let gdn = layers.first(where: { $0.linearAttn != nil })?.linearAttn {
            precheckGDN(gdn)
            precheckLinear(gdn.outProj, "gdn_out")
        }
        if let attention =
            layers.first(where: { $0.selfAttn != nil })?.selfAttn
        {
            precheckLinear(attention.qProj, "q_proj")
            precheckLinear(attention.oProj, "o_proj")
        }
        if let moe = layers.first?.mlp {
            precheckLinear(moe.sharedExpert.downProj, "shared_down")
        }
    }
}
