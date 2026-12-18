// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The hyper-connection mixer's low-rank down rows and raw inject rows of a
// prompt window (481 to 512 rows) in one launch, then the partition sum and
// silu(x / 4) in a second.
//
// MLX runs the down bank (8,192 -> 256, 8-bit g64) as its NAX split-K
// matmul: four K partitions of 64 x 64 output tiles (`qmm_t_nax_staged_impl`,
// 16 rows per SIMD group, 16x32x16 tensor ops over 16-deep K slices in
// ascending order, fp32), then a launch that sums the partitions in order
// and rounds once. The first launch here runs those tiles with the same
// loads, dequantization and multiply order, and after them, in the same
// grid, the inject row groups of `CBv2Qwen4HCInjectDirect` (the same 8 x 8
// matrix chains per partition, with each partition's operands loaded before
// its chain). The second launch sums the partitions in order from zero in
// fp32, rounds once, and applies `scaledSilu`'s ops on bfloat16. The tile
// loop is transcribed from Apple MLX (`quantized_nax.h`; MIT, Copyright ©
// 2023-2025 Apple Inc.).
//
// Both outputs are compared bit for bit with MLX and `scaledSilu` at load
// on the checkpoint's banks; a difference keeps the original launches.
// Kill: DARKBLOOM_QWEN4_HC_DOWN_INJECT=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpHCPrefillDown {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_INJECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false

    private typealias Bank = (weight: MLXArray, scales: MLXArray, biases: MLXArray)

    private static func bank(_ linear: Linear, outputs: Int) -> Bank? {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.groupSize == 64, q.bits == 8,
            q.globalScale == nil, let biases = q.biases, q.weight.dtype == .uint32,
            q.scales.dtype == .bfloat16, biases.dtype == .bfloat16,
            q.weight.shape == [outputs, 2048], q.scales.shape == [outputs, 128],
            biases.shape == q.scales.shape
        else { return nil }
        return (q.weight, q.scales, biases)
    }

    /// `qmm_nax_k_partitions` (`quantized.cpp`) for `rows` x 256 x 8,192, g64.
    static func partitions(rows: Int) -> Int {
        let tiles = (256 / 64) * ((rows + 63) / 64)
        let align = 64
        var split = 1
        while split < 4, tiles * split * 2 <= 256, 8192 % (split * 2 * align) == 0,
            8192 / (split * 2) >= 256
        {
            split *= 2
        }
        return split
    }

    /// `(act, raw)`: silu(down(normed) / 4) `[1, T, 256]` and the raw inject
    /// rows `[1, T, 4]`, or nil when the launch does not serve this window.
    static func project(_ normed: MLXArray, down: Linear, inject: Linear) -> (MLXArray, MLXArray)? {
        guard enabled, lock.withLock({ verified }) else { return nil }
        return launch(normed, down: down, inject: inject)
    }

    private static func launch(_ normed: MLXArray, down: Linear, inject: Linear) -> (MLXArray, MLXArray)? {
        guard normed.ndim == 3, normed.dim(0) == 1, normed.dim(2) == 8192,
            normed.dtype == .bfloat16, (481 ... 512).contains(normed.dim(1)),
            Qwen4ExpHCPrefillNax.available,
            CBv2Qwen4HCInjectDirect.partitions(rows: normed.dim(1), inputs: 8192) == 32,
            partitions(rows: normed.dim(1)) == 4,
            let d = bank(down, outputs: 256), let i = bank(inject, outputs: 4)
        else { return nil }
        // MLX's floor for its own affine tile would take the down bank instead.
        if Qwen4ExpAffineQMM.isEnabled(),
            Qwen4ExpAffineQMM.matchesGeometry(
                tokens: normed.dim(1), inputDim: 8192, outputDim: 256, bits: 8, groupSize: 64)
        {
            return nil
        }
        let rows = normed.dim(1)
        let tiles = (256 / 64) * ((rows + 63) / 64) * 4
        let groups = (rows + 7) / 8
        let first = joint(
            [normed.reshaped([rows, 8192]), d.weight, d.scales, d.biases, i.weight, i.scales, i.biases],
            template: [("T", DType.bfloat16), ("P", 4), ("IP", 32), ("S", 4), ("KI", 8192)],
            grid: ((tiles + groups) * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[4, rows, 256], [rows, 4]], outputDTypes: [.float32, .bfloat16])
        guard first.count == 2 else { return nil }
        let second = sumSilu(
            [first[0]], template: [("T", DType.bfloat16)],
            grid: (rows * 64, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[rows, 256]], outputDTypes: [.bfloat16])
        guard let act = second.first else { return nil }
        return (act.reshaped([1, rows, 256]), first[1].reshaped([1, rows, 4]))
    }

    /// Load-time comparison with MLX's down and inject matmuls and
    /// `scaledSilu` on the first mixer's banks.
    static func preCheck(_ mixer: Qwen4ExpGatedResidual?) {
        guard enabled, let mixer, let inject = mixer.blockInjectWeight, mixer.hcCount == 4 else { return }
        let down = mixer.inputMixWeightDown
        let ok = (try? withError { fault -> Bool in
            for (seed, rows) in [481, 496, 512, 512].enumerated() {
                let x = (MLXRandom.normal([1, rows, 8192], key: MLXRandom.key(UInt64(8700 + seed)))
                    * Float(1 + 7 * (seed % 2))).asType(.bfloat16)
                guard let got = launch(x, down: down, inject: inject) else { return false }
                let wantAct = Qwen4ExpHCPrefillNax.scaledSilu(
                    Qwen4ExpAffineQMM.apply(down, x), hcCount: 4)
                let wantRaw = Qwen4ExpAffineQMM.apply(inject, x)
                try fault.check()
                try checkedEval(got.0, got.1, wantAct, wantRaw)
                guard Qwen4ExpPrefillMoE.sameBits(got.0, wantAct),
                    Qwen4ExpPrefillMoE.sameBits(got.1, wantRaw)
                else { return false }
            }
            return true
        }) ?? false
        lock.withLock { verified = ok }
        FileHandle.standardError.write(
            Data("[qwen4-hc-down-inject] load-time comparison \(ok ? "passed" : "declined")\n".utf8))
    }

    // MLX quantized_nax.h, QuantizedBlockLoaderStaged for 8-bit 64 x 64 tiles
    // and 128 threads (Apple, MIT): 32 bytes of one weight row per thread,
    // stored in the bank-conflict-free 16 KiB XOR-swizzled layout.
    private static let loaderHeader = """
        #include <metal_simdgroup_matrix>

        template <typename T>
        struct HcdLoad8 {
          uint32_t raw[8];
          T scale;
          T bias;
          void fetch(const device uint8_t* src, const device T* sc, const device T* bs, int k) thread {
            auto p = (const device uint32_t*)(src + k);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) raw[i] = p[i];
            const int g = k / 64;
            scale = sc[g];
            bias = bs[g];
          }
          void store(threadgroup T* dst_tile, int bi, int bj) const thread {
            T v[32];
            const float s = float(scale);
            const float bb = float(bias);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) {
              const uint32_t wv = raw[i];
              v[4 * i + 0] = static_cast<T>(s * float(wv & 0xffu) + bb);
              v[4 * i + 1] = static_cast<T>(s * float((wv >> 8) & 0xffu) + bb);
              v[4 * i + 2] = static_cast<T>(s * float((wv >> 16) & 0xffu) + bb);
              v[4 * i + 3] = static_cast<T>(s * float((wv >> 24) & 0xffu) + bb);
            }
            const int row_base = (bi / 4) * 64 + (bi % 4) * 8;
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 32; i += 8) {
              const int col = bj + i;
              const int panel = col / 16;
              const int piece = ((col / 8) & 1) ^ (panel >> 1);
              const int offset = panel * 1024 + row_base + piece * 32;
              *(threadgroup vec<T, 8>*)(dst_tile + offset) = *(thread vec<T, 8>*)(v + i);
            }
          }
        };

        """

    private static let joint = MLXFast.metalKernel(
        name: "qwen4_hc_down_inject",
        inputNames: ["x", "w", "scales", "biases", "iw", "iscales", "ibiases"],
        outputNames: ["part", "raw"],
        source: jointSource,
        header: Qwen4ExpHCPrefillNax.header + loaderHeader,
        ensureRowContiguous: true)

    private static let sumSilu = MLXFast.metalKernel(
        name: "qwen4_hc_down_sum_silu",
        inputNames: ["part"],
        outputNames: ["act"],
        source: """
            const uint i4 = thread_position_in_grid.x;
            const int MN4 = (int(part_shape[1]) * int(part_shape[2])) >> 2;
            if (int(i4) < MN4) {
                const device float4* p4 = (const device float4*)part;
                float4 o = float4(0.0f);
                const int nP = int(part_shape[0]);
                for (int p = 0; p < nP; p++) {
                    o += p4[size_t(p) * size_t(MN4) + size_t(i4)];
                }
                vec<T, 4> out_v;
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; c++) {
                    T d = static_cast<T>(o[c]);
                    T s = d / T(4.0f);
                    T g = hcn_sigmoid(s);
                    out_v[c] = s * g;
                }
                ((device vec<T, 4>*)act)[i4] = out_v;
            }
            """,
        header: Qwen4ExpHCPrefillNax.header,
        ensureRowContiguous: true)

    // Threadgroups [0, tiles): MLX's split-K tiles in its grid order (64-column
    // tile, then 64-row tile, then partition). Threadgroups [tiles, ...): the
    // inject row groups, 8 rows each, four SIMD groups of 8 partitions.
    private static let jointSource = """
        constexpr int TS = 64 * 64;
        threadgroup T Ws[2 * TS];
        const int M = int(x_shape[0]);
        const int K = int(x_shape[1]);
        const int N = int(scales_shape[0]);
        const int mt = (M + 63) / 64;
        const int tiles = (N / 64) * mt * P;
        const int tg = int(threadgroup_position_in_grid.x);
        const uint sg = simdgroup_index_in_threadgroup;
        if (tg < tiles) {
            const int KP = K / P;
            const int pz = tg / ((N / 64) * mt);
            const int y_row = ((tg / (N / 64)) % mt) * 64;
            const int y_col = (tg % (N / 64)) * 64;
            const ushort lane = ushort(thread_index_in_simdgroup);
            const int k0 = pz * KP;
            const int tix = int(sg) * 32 + int(lane);
            const int bi = (32 * tix) / 64;
            const int bj = (32 * tix) % 64;
            const device uint8_t* lsrc = (const device uint8_t*)w + size_t(y_col + bi) * K + k0 + bj;
            const device T* lsc = scales + size_t(y_col + bi) * (K / 64) + k0 / 64;
            const device T* lbs = biases + size_t(y_col + bi) * (K / 64) + k0 / 64;
            HcdLoad8<T> ld;
            const int tile_rows = min(64, M - y_row);
            const int sm = 16 * int(sg);
            const int rows = min(16, tile_rows - sm);
            const short2 sc = hcn_frag_coord(lane);
            const int r0 = min(sm + int(sc.y), tile_rows - 1);
            const int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
            const device T* x0 = x + size_t(y_row + r0) * K + k0 + sc.x;
            const device T* x1 = x + size_t(y_row + r1) * K + k0 + sc.x;
            hcn_acc D[4] = {hcn_acc(0), hcn_acc(0), hcn_acc(0), hcn_acc(0)};
            vec<T, 4> a_cur[4][2];
            vec<T, 4> a_next[4][2];
            ld.fetch(lsrc, lsc, lbs, 0);
            ld.store(Ws, bi, bj);
            if (rows > 0) {
                for (short s = 0; s < 4; s++) {
                    a_cur[s][0] = *(const device vec<T, 4>*)(x0 + s * 16);
                    a_cur[s][1] = *(const device vec<T, 4>*)(x1 + s * 16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int k = 0, it = 0; k < KP; k += 64, it++) {
                const bool more = k + 64 < KP;
                if (more) ld.fetch(lsrc, lsc, lbs, k + 64);
                if (rows > 0) {
                    if (more) {
                        const int kn = k + 64;
                        _Pragma("clang loop unroll(full)")
                        for (short s = 0; s < 4; s++) {
                            a_next[s][0] = *(const device vec<T, 4>*)(x0 + kn + s * 16);
                            a_next[s][1] = *(const device vec<T, 4>*)(x1 + kn + s * 16);
                        }
                    }
                    const threadgroup T* ws = Ws + (it & 1) * TS;
                    _Pragma("clang loop unroll(full)")
                    for (short s = 0; s < 4; s++) {
                        const int lane_off = (int(lane) * 4) ^ ((s >> 1) * 32);
                        vec<T, 8> a;
                        for (short c = 0; c < 4; c++) {
                            a[c] = a_cur[s][0][c];
                            a[4 + c] = a_cur[s][1][c];
                        }
                        _Pragma("clang loop unroll(full)")
                        for (short j = 0; j < 4; j += 2) {
                            const threadgroup T* p0 = ws + s * 1024 + j * 256 + lane_off;
                            const threadgroup T* p1 = p0 + 256;
                            vec<T, 8> b0, b1;
                            _Pragma("clang loop unroll(full)")
                            for (short h = 0; h < 2; h++) {
                                const vec<T, 4> u0 = *(const threadgroup vec<T, 4>*)(p0 + h * 128);
                                const vec<T, 4> u1 = *(const threadgroup vec<T, 4>*)(p1 + h * 128);
                                for (short c = 0; c < 4; c++) {
                                    b0[h * 4 + c] = u0[c];
                                    b1[h * 4 + c] = u1[c];
                                }
                            }
                            hcn_mma<T>(D[j], D[j + 1], a, b0, b1);
                        }
                    }
                    if (more) {
                        for (short s = 0; s < 4; s++) {
                            a_cur[s][0] = a_next[s][0];
                            a_cur[s][1] = a_next[s][1];
                        }
                    }
                }
                if (more) {
                    ld.store(Ws + ((it + 1) & 1) * TS, bi, bj);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (rows > 0) {
                device float* yp = part + size_t(pz) * M * N + size_t(y_row + sm) * N + y_col;
                for (short j = 0; j < 4; j++) {
                    for (short i = 0; i < 8; i++) {
                        const int r = sc.y + (i / 4) * 8;
                        const int c = j * 16 + sc.x + (i % 4);
                        if (r < rows) yp[r * N + c] = D[j][i];
                    }
                }
            }
        } else {
            typedef metal::simdgroup_matrix<float, 8, 8> mat_t;
            const int row0 = (tg - tiles) * 8;
            const short lane = short(thread_index_in_simdgroup);
            const short qid = lane / 4;
            const short fm = (qid & 4) + ((lane / 2) % 4);
            const short fn = (qid & 2) * 2 + (lane % 2) * 2;
            constexpr int KP = KI / IP;
            constexpr int EACH = IP / S;
            constexpr int NB = KP / 8;
            threadgroup float (*park)[32] = (threadgroup float (*)[32])(Ws);
            const int row = row0 + fm;
            const bool live = row < M;
            const device T* xr = x + size_t(live ? row : 0) * size_t(KI) + fn;
            const device uint8_t* wb = (const device uint8_t*)iw;
            for (int e = 0; e < EACH; e++) {
                const int ip = int(sg) * EACH + e;
                const int k0 = ip * KP;
                uint xa[NB];
                uchar wq[2][NB];
                float sv[2][KP / 64];
                float bv[2][KP / 64];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NB; i++) {
                    xa[i] = live ? *(const device uint*)(xr + k0 + 8 * i) : 0u;
                }
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 2; j++) {
                    const bool on = fn + j < 4;
                    const int wr = on ? fn + j : 0;
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < NB; i++) {
                        wq[j][i] = on ? wb[wr * KI + k0 + 8 * i + fm] : uchar(0);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int g = 0; g < KP / 64; g++) {
                        sv[j][g] = on ? float(iscales[wr * (KI / 64) + k0 / 64 + g]) : 0.0f;
                        bv[j][g] = on ? float(ibiases[wr * (KI / 64) + k0 / 64 + g]) : 0.0f;
                    }
                }
                float2 C = float2(0.0f);
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < NB; i++) {
                    const int g = i / 8;
                    const uint pr = xa[i];
                    float2 A = float2(
                        float(as_type<T>(ushort(pr & 0xffffu))), float(as_type<T>(ushort(pr >> 16))));
                    float2 B = float2(0.0f);
                    if (fn < 4) {
                        for (short j = 0; j < 2; j++) {
                            B[j] = float(static_cast<T>(sv[j][g] * float(wq[j][i]) + bv[j][g]));
                        }
                    }
                    mat_t Am, Bm, Cm, Dm;
                    reinterpret_cast<thread float2&>(Am.thread_elements()) = A;
                    reinterpret_cast<thread float2&>(Bm.thread_elements()) = B;
                    reinterpret_cast<thread float2&>(Cm.thread_elements()) = C;
                    simdgroup_multiply_accumulate(Dm, Am, Bm, Cm);
                    C = reinterpret_cast<thread float2&>(Dm.thread_elements());
                }
                if (fn < 4) {
                    park[ip][fm * 4 + fn] = C[0];
                    park[ip][fm * 4 + fn + 1] = C[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const int r = row0 + lane / 4;
                if (r < M) {
                    float total = 0;
                    for (int p = 0; p < IP; p++) {
                        total += park[p][lane];
                    }
                    raw[r * 4 + lane % 4] = static_cast<T>(total);
                }
            }
        }
        """
}
