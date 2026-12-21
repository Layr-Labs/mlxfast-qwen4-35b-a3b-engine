// Copyright © 2026 Eigen Labs.
//
// Pure FP32 Chunkwise WY Gated Delta Rule (C = 64) for Qwen4 GDN prefill
// (`T = 256` and `T = 512`) on Metal 4 matrix units (`matmul2d`).
//
// Replaces 256/512 serial scalar recurrence steps with 4/8 parallel 64-token
// WY chunks using exact FP32 algebraic equivalence (`relaxed_precision = false`):
//   1. `prep`:   per-chunk log-decay prefix sums, `KK = K @ K^T`, 4x16 block
//                unit-lower-triangular inversion `T = (I + M)^{-1}`, `U`, `W`,
//                `K_dec`, and `Q_dec` (`32 x NCH` threadgroups, `24.5 KiB` TGP).
//   2. `state`:  sequential scan over only `NCH` (4 or 8) chunks keeping FP32
//                state `S [64, 128]` resident in `32 KiB` TGP (`32 x 2` TGs),
//                computing both `V_new = U - W @ S^T` and `Y_inter = Q_dec @ S^T`
//                in-place to eliminate `S_hist` device memory traffic.
//   3. `out`:    parallel intra-chunk `QK = tril((Q @ K^T) * decay)` and
//                `Y = bfloat(Y_inter + QK @ V_new)` (`32 x NCH` TGs).
//
// Load-time verification checks strict numerical agreement against `PromptDelta`
// incumbent (0 non-finite, scale-aware <= 2 BF16 ULPs, <= 1e-4 rel/abs FP32 state, >= 99% exact
// BF16 bits, and 0-ULP bit equality between `2 x 256` and `512`) followed by a
// 10-window cold-DRAM ABBA race (`cutoff: 0.96`). On non-Metal-4 devices or any
// check/race failure, the incumbent sequential path stays active untouched.
// Kill: `DARKBLOOM_QWEN4_GDN_PREFILL_WY=0`.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpGDNPrefillWY {
    private typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PREFILL_WY")
    private static let forced =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_PREFILL_WY"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "force"

    private struct Plan {
        let prep: Launch
        let state: Launch
        let out: Launch
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var prepared: (device: Device, plans: [Int: Plan])?

    static func reset() {
        lock.withLock { prepared = nil }
    }

    private static func say(_ msg: String) {
        FileHandle.standardError.write(Data("[qwen4-gdn-prefill-wy] \(msg)\n".utf8))
    }

    private static func makePlan(tokens t: Int) -> Plan? {
        guard t == 256 || t == 512 else { return nil }
        let nch = t / 64
        let tmpl: [(String, any KernelTemplateArg)] = [("T_STEPS", t), ("NCH", nch)]
        let prep = prepKernel.prepare(
            template: tmpl,
            grid: (128 * 32, nch, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [
                [32, t, 128],     // U
                [32, t, 128],     // W
                [32, t, 128],     // K_dec
                [32, t, 128],     // Q_dec
                [32, nch, 64],    // g_cum
                [32, nch],        // g_chunk
            ],
            outputDTypes: [.float32, .float32, .float32, .float32, .float32, .float32])
        let state = stateKernel.prepare(
            template: tmpl,
            grid: (128 * 32, 2, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [
                [32, t, 128],       // V_new
                [32, t, 128],       // Y_inter
                [1, 32, 128, 128],  // S_out
            ],
            outputDTypes: [.float32, .float32, .float32])
        let out = outKernel.prepare(
            template: tmpl,
            grid: (128 * 32, nch, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, t, 32, 128]],
            outputDTypes: [.bfloat16])
        return Plan(prep: prep, state: state, out: out)
    }

    private static func run(
        _ plan: Plan, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray,
        state: MLXArray
    ) -> [MLXArray] {
        let p = plan.prep([q, k, v, g, beta])
        guard p.count == 6 else { return [] }
        let st = plan.state([p[0], p[1], p[3], p[2], p[5], state])
        guard st.count == 3 else { return [] }
        let y = plan.out([q, k, st[0], st[1], p[4]])
        guard y.count == 1 else { return [] }
        return [y[0], st[2]]
    }

    static func update(
        q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, state: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard enabled else { return nil }
        let t = q.dim(1)
        guard t == 256 || t == 512,
            let entry = lock.withLock({ prepared }),
            entry.device == Device.defaultDevice(),
            let plan = entry.plans[t],
            q.shape == [1, t, 16, 128], k.shape == q.shape, v.shape == [1, t, 32, 128],
            a.shape == [1, t, 32], b.shape == a.shape,
            q.dtype == .bfloat16, k.dtype == .bfloat16, v.dtype == .bfloat16,
            a.dtype == .bfloat16, b.dtype == .bfloat16,
            state.shape == [1, 32, 128, 128], state.dtype == .float32
        else { return nil }
        let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: aLog, dtBias: dtBias)
        guard gates.g.dtype == .float32, gates.beta.dtype == .float32,
            gates.g.shape == a.shape, gates.beta.shape == b.shape
        else { return nil }
        let res = run(plan, q: q, k: k, v: v, g: gates.g, beta: gates.beta, state: state)
        guard res.count == 2 else { return nil }
        return (res[0], res[1])
    }

    private struct Sample {
        let q, k, v, a, b, g, beta, state: MLXArray
    }

    private static func makeSample(
        _ layer: Qwen35GatedDeltaNet, seed: UInt64, tokens t: Int, warm: Bool
    ) -> Sample {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 6)
        let rawQ = MLXRandom.normal([1, t, 16, 128], key: keys[0])
        let rawK = MLXRandom.normal([1, t, 16, 128], key: keys[1])
        let q = (rawQ * rsqrt((rawQ * rawQ).sum(axis: -1, keepDims: true) + Float(1e-6))
            * pow(Float(128), -0.5)).asType(.bfloat16)
        let k = (rawK * rsqrt((rawK * rawK).sum(axis: -1, keepDims: true) + Float(1e-6)))
            .asType(.bfloat16)
        let v = (MLXRandom.normal([1, t, 32, 128], key: keys[2]) * 0.5).asType(.bfloat16)
        let a = (MLXRandom.normal([1, t, 32], key: keys[3]) * 0.5).asType(.bfloat16)
        let b = (MLXRandom.normal([1, t, 32], key: keys[4]) * 0.5).asType(.bfloat16)
        let gates = Qwen4ExpFusions.gdnGates(a: a, b: b, aLog: layer.aLog, dtBias: layer.dtBias)
        let state = warm
            ? (MLXRandom.normal([1, 32, 128, 128], key: keys[5]) * 0.1)
            : MLXArray.zeros([1, 32, 128, 128], dtype: .float32)
        eval(q, k, v, a, b, gates.g, gates.beta, state)
        return Sample(q: q, k: k, v: v, a: a, b: b, g: gates.g, beta: gates.beta, state: state)
    }

    private static func checkAccuracy(
        got: [MLXArray], ref: [MLXArray], label: String
    ) throws -> Bool {
        guard got.count == 2, ref.count == 2 else { return false }
        let yGot = got[0].asType(.float32), yRef = ref[0].asType(.float32)
        let sGot = got[1], sRef = ref[1]
        let finiteY = all(isFinite(yGot))
        let finiteS = all(isFinite(sGot))
        let maxY = MLX.max(MLX.abs(yGot - yRef))
        let maxRefY = MLX.max(MLX.abs(yRef))
        let maxS = MLX.max(MLX.abs(sGot - sRef))
        let maxRefS = MLX.max(MLX.abs(sRef))
        let exactFrac = mean((got[0].view(dtype: .uint16) .== ref[0].view(dtype: .uint16)).asType(.float32))
        try checkedEval([finiteY, finiteS, maxY, maxRefY, maxS, maxRefS, exactFrac])
        let yErr = maxY.item(Float.self)
        let sErr = maxS.item(Float.self)
        let tolY = max(maxRefY.item(Float.self) * Float(0.016), Float(1e-3))
        let tolS = max(maxRefS.item(Float.self) * Float(1e-4), Float(1e-4))
        let ok = finiteY.item(Bool.self) && finiteS.item(Bool.self)
            && yErr <= tolY && sErr <= tolS
            && exactFrac.item(Float.self) >= 0.99
        if !ok {
            say(String(
                format: "%@ accuracy failed: finite=(%@,%@) maxY=%.2e(tol=%.2e) maxS=%.2e(tol=%.2e) exact=%.4f",
                label, "\(finiteY.item(Bool.self))", "\(finiteS.item(Bool.self))",
                yErr, tolY, sErr, tolS, exactFrac.item(Float.self)))
        }
        return ok
    }

    /// Qualify `T = 256` and `T = 512` Chunkwise WY plans on this GPU against
    /// the active sequential incumbent (`incumbent(q, k, v, g, beta, state)`).
    static func prepare(
        _ layer: Qwen35GatedDeltaNet,
        incumbent: (_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ a: MLXArray, _ b: MLXArray, _ state: MLXArray) -> [MLXArray]
    ) {
        let device = Device.defaultDevice()
        guard enabled, device.deviceType == .gpu, Qwen4ExpGDNPrefill.isEnabled,
            layer.numKHeads == 16, layer.numVHeads == 32,
            layer.headKDim == 128, layer.headVDim == 128
        else { return }
        CBv2DeferredHostFill.resolveBeforeEvaluation()

        var winners = [Int: Plan]()
        var notes = [String]()
        var passedPlans = [Int: Plan]()

        // 1. Accuracy check on T=256 and T=512 (cold + warm states)
        for t in [256, 512] {
            guard let plan = makePlan(tokens: t) else { continue }
            let ok = (try? withError { fault -> Bool in
                for (i, warm) in [false, true].enumerated() {
                    let s = makeSample(layer, seed: UInt64(74000 + t * 10 + i), tokens: t, warm: warm)
                    let got = run(plan, q: s.q, k: s.k, v: s.v, g: s.g, beta: s.beta, state: s.state)
                    let ref = incumbent(s.q, s.k, s.v, s.a, s.b, s.state)
                    try fault.check()
                    guard try checkAccuracy(got: got, ref: ref, label: "T=\(t) warm=\(warm)") else {
                        return false
                    }
                }
                return true
            }) ?? false
            if ok {
                passedPlans[t] = plan
            } else {
                notes.append("T=\(t):unavailable/mismatch")
            }
        }

        // 2. Verify exact 0-ULP split/whole invariance (2x256 == 512) so SPLIT_ROWS
        // and selectSchedule bit-equality checks stay 100% consistent.
        if let p256 = passedPlans[256], let p512 = passedPlans[512] {
            let splitSame = (try? withError { fault -> Bool in
                let s = makeSample(layer, seed: 74999, tokens: 512, warm: true)
                let whole = run(p512, q: s.q, k: s.k, v: s.v, g: s.g, beta: s.beta, state: s.state)
                let a = run(
                    p256,
                    q: contiguous(s.q[0..., 0 ..< 256]), k: contiguous(s.k[0..., 0 ..< 256]),
                    v: contiguous(s.v[0..., 0 ..< 256]), g: contiguous(s.g[0..., 0 ..< 256]),
                    beta: contiguous(s.beta[0..., 0 ..< 256]), state: s.state)
                guard a.count == 2, whole.count == 2 else { return false }
                let b = run(
                    p256,
                    q: contiguous(s.q[0..., 256 ..< 512]), k: contiguous(s.k[0..., 256 ..< 512]),
                    v: contiguous(s.v[0..., 256 ..< 512]), g: contiguous(s.g[0..., 256 ..< 512]),
                    beta: contiguous(s.beta[0..., 256 ..< 512]), state: a[1])
                guard b.count == 2 else { return false }
                let joinedY = concatenated([a[0], b[0]], axis: 1)
                try fault.check()
                return try Qwen4ExpGDNPrefill.sameBits([joinedY, b[1]], whole)
            }) ?? false
            if !splitSame {
                say("2x256 vs 512 bit invariance failed; disabling WY")
                return
            }
        }

        // 3. Cold-DRAM 10-window ABBA race against incumbent for each verified length
        for t in [256, 512] {
            guard let plan = passedPlans[t] else { continue }
            if forced {
                winners[t] = plan
                notes.append("T=\(t):forced")
                continue
            }
            let samples = (0 ..< 10).map { i in
                makeSample(layer, seed: UInt64(75000 + t * 100 + i), tokens: t, warm: i % 2 == 1)
            }
            func timeAll(_ useWY: Bool) -> Double? {
                var outs = [MLXArray]()
                outs.reserveCapacity(samples.count * 2)
                for s in samples {
                    let r = useWY
                        ? run(plan, q: s.q, k: s.k, v: s.v, g: s.g, beta: s.beta, state: s.state)
                        : incumbent(s.q, s.k, s.v, s.a, s.b, s.state)
                    guard r.count == 2 else { return nil }
                    outs.append(r[0]); outs.append(r[1])
                }
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(outs)
                let dt = DispatchTime.now().uptimeNanoseconds - t0
                return dt == 0 ? nil : Double(dt)
            }
            guard timeAll(false) != nil, timeAll(true) != nil else {
                notes.append("T=\(t):race-error")
                continue
            }
            let trials = 12
            var ratios = [Double]()
            var valid = true
            for trial in 0 ..< trials {
                let wyFirst = (trial & 1) == 1
                guard let first = timeAll(wyFirst), let second = timeAll(!wyFirst) else {
                    valid = false; break
                }
                ratios.append(wyFirst ? (first / second) : (second / first))
            }
            if valid, ratios.count == trials {
                let med = ratios.sorted()[trials / 2]
                if med < 0.96 {
                    winners[t] = plan
                    notes.append(String(format: "T=%d:selected(%.4f)", t, med))
                } else {
                    notes.append(String(format: "T=%d:slower(%.4f)", t, med))
                }
            }
        }

        if !winners.isEmpty {
            lock.withLock { prepared = (device, winners) }
        }
        say(notes.isEmpty ? "no plans" : notes.joined(separator: ", "))
    }

    // MARK: - Metal 4 FP32 Chunkwise WY Kernels

    private static let mppHeader = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        """

    private static let prepKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wy_prep",
        inputNames: ["Q_in", "K_in", "V_in", "g_in", "beta_in"],
        outputNames: ["U_out", "W_out", "K_dec_out", "Q_dec_out", "g_cum_out", "g_chunk_out"],
        source: prepSource,
        header: mppHeader,
        ensureRowContiguous: true)

    private static let stateKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wy_state",
        inputNames: ["U", "W", "Q_dec", "K_dec", "g_chunk", "S_in"],
        outputNames: ["V_new", "Y_inter", "S_out"],
        source: stateSource,
        header: mppHeader,
        ensureRowContiguous: true)

    private static let outKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_wy_out",
        inputNames: ["Q_in", "K_in", "V_new", "Y_inter", "g_cum"],
        outputNames: ["Y_out"],
        source: outSource,
        header: mppHeader,
        ensureRowContiguous: true)

    private static let prepSource = """
        const uint hv = threadgroup_position_in_grid.x;
        const uint hk = hv >> 1u;
        const uint ch = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint tid = sid * 32u + lane;
        const uint t0 = ch * 64u;

        threadgroup float G_tg[64];
        threadgroup float B_tg[64];
        threadgroup float A_tg[64 * 64];
        threadgroup float K_tg[64 * 32];

        if (tid < 64u) {
          const float gv = max(g_in[(t0 + tid) * 32u + hv], 1e-30f);
          G_tg[tid] = log(gv);
          B_tg[tid] = beta_in[(t0 + tid) * 32u + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid == 0u) {
          float v0 = simd_prefix_inclusive_sum(G_tg[lane]);
          G_tg[lane] = v0;
          float base = simd_broadcast(v0, 31u);
          G_tg[32u + lane] = simd_prefix_inclusive_sum(G_tg[32u + lane]) + base;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) g_cum_out[(hv * uint(NCH) + ch) * 64u + tid] = G_tg[tid];
        if (tid == 0u) g_chunk_out[hv * uint(NCH) + ch] = exp(G_tg[63]);

        // 1. KK = K @ K^T (4 slices of 32) while emitting K_dec and Q_dec.
        {
          constexpr auto desc_kk = matmul2d_descriptor(
              64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
          matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Kt(K_tg, dextents<int32_t, 2>(32, 64));
          auto ks0 = Kt.template slice<32, 64>(0, 0);
          auto acc = op_kk.template get_destination_cooperative_tensor<decltype(ks0), decltype(ks0), float>();
          for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
          for (int kh = 0; kh < 4; ++kh) {
            for (uint i = tid; i < 64u * 32u; i += 128u) {
              const uint r = i >> 5u, c = i & 31u;
              const uint in_idx = ((t0 + r) * 16u + hk) * 128u + uint(kh) * 32u + c;
              const uint out_idx = ((hv * uint(T_STEPS) + t0 + r) * 128u) + uint(kh) * 32u + c;
              const float kv = float(K_in[in_idx]);
              const float qv = float(Q_in[in_idx]);
              K_tg[i] = kv;
              K_dec_out[out_idx] = kv * exp(G_tg[63] - G_tg[r]);
              Q_dec_out[out_idx] = qv * exp(G_tg[r]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto ks = Kt.template slice<32, 64>(0, 0);
            op_kk.run(ks, ks, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
              const auto at = acc.get_multidimensional_index(i);
              const uint r = uint(at[1]), c = uint(at[0]);
              A_tg[r * 64u + c] = (c < r)
                  ? (B_tg[r] * exp(G_tg[r] - G_tg[c]) * acc[i])
                  : ((c == r) ? 1.0f : 0.0f);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact 4x16 block unit-lower-triangular inversion T = (I + M)^{-1}.
        {
          const uint b0 = sid * 16u;
          for (uint i = 1u; i < 16u; ++i) {
            float s = 0.0f;
            if (lane < i) {
              s = -A_tg[(b0 + i) * 64u + (b0 + lane)];
              for (uint k = lane + 1u; k < i; ++k) {
                s -= A_tg[(b0 + i) * 64u + (b0 + k)] * A_tg[(b0 + k) * 64u + (b0 + lane)];
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) A_tg[(b0 + i) * 64u + (b0 + lane)] = s;
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          const uint pair = sid >> 1u, half_sg = sid & 1u;
          const uint top0 = pair * 32u, bot0 = top0 + 16u;
          for (uint idx = half_sg * 32u + lane; idx < 256u; idx += 64u) {
            const uint r = idx >> 4u, c = idx & 15u;
            float s = 0.0f;
            for (uint k = c; k < 16u; ++k) {
              s += A_tg[(bot0 + r) * 64u + (top0 + k)] * A_tg[(top0 + k) * 64u + (top0 + c)];
            }
            K_tg[(pair * 16u + r) * 32u + c] = s;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint idx = half_sg * 32u + lane; idx < 256u; idx += 64u) {
            const uint r = idx >> 4u, c = idx & 15u;
            float s = 0.0f;
            for (uint k = 0u; k <= r; ++k) {
              s -= A_tg[(bot0 + r) * 64u + (bot0 + k)] * K_tg[(pair * 16u + k) * 32u + c];
            }
            A_tg[(bot0 + r) * 64u + (top0 + c)] = s;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          constexpr auto desc32 = matmul2d_descriptor(
              32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
          matmul2d<desc32, execution_simdgroups<4>> op32;
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> At(A_tg, dextents<int32_t, 2>(64, 64));
          auto b32 = At.template slice<32, 32>(0, 32);
          auto t00 = At.template slice<32, 32>(0, 0);
          auto tmp = op32.template get_destination_cooperative_tensor<decltype(b32), decltype(t00), float>();
          op32.run(b32, t00, tmp);
          for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
              const auto at = tmp.get_multidimensional_index(i);
              K_tg[uint(at[1]) * 32u + uint(at[0])] = tmp[i];
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Tmp(K_tg, dextents<int32_t, 2>(32, 32));
          auto t11 = At.template slice<32, 32>(32, 32);
          auto tmps = Tmp.template slice<32, 32>(0, 0);
          op32.run(t11, tmps, tmp);
          for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
              const auto at = tmp.get_multidimensional_index(i);
              A_tg[(32u + uint(at[1])) * 64u + uint(at[0])] = -tmp[i];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. U = T @ (beta * V) and W = T @ (beta * exp(G) * K).
        {
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Tt(A_tg, dextents<int32_t, 2>(64, 64));
          constexpr auto desc_uw = matmul2d_descriptor(
              64, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
          matmul2d<desc_uw, execution_simdgroups<4>> op_uw;
          auto ts = Tt.template slice<64, 64>(0, 0);
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Vt(K_tg, dextents<int32_t, 2>(32, 64));
          auto vs0 = Vt.template slice<32, 64>(0, 0);
          auto au = op_uw.template get_destination_cooperative_tensor<decltype(ts), decltype(vs0), float>();
          for (int kh = 0; kh < 4; ++kh) {
            for (uint i = tid; i < 64u * 32u; i += 128u) {
              const uint r = i >> 5u, c = i & 31u;
              K_tg[i] = float(V_in[((t0 + r) * 32u + hv) * 128u + uint(kh) * 32u + c]) * B_tg[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto vs = Vt.template slice<32, 64>(0, 0);
            op_uw.run(ts, vs, au);
            for (uint16_t i = 0; i < au.get_capacity(); ++i) {
              if (au.is_valid_element(i)) {
                const auto at = au.get_multidimensional_index(i);
                U_out[((hv * uint(T_STEPS) + t0 + uint(at[1])) * 128u) + uint(kh) * 32u + uint(at[0])] = au[i];
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 64u * 32u; i += 128u) {
              const uint r = i >> 5u, c = i & 31u;
              K_tg[i] = float(K_in[((t0 + r) * 16u + hk) * 128u + uint(kh) * 32u + c]) * (B_tg[r] * exp(G_tg[r]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto ks2 = Vt.template slice<32, 64>(0, 0);
            op_uw.run(ts, ks2, au);
            for (uint16_t i = 0; i < au.get_capacity(); ++i) {
              if (au.is_valid_element(i)) {
                const auto at = au.get_multidimensional_index(i);
                W_out[((hv * uint(T_STEPS) + t0 + uint(at[1])) * 128u) + uint(kh) * 32u + uint(at[0])] = au[i];
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
        """

    private static let stateSource = """
        const uint hv = threadgroup_position_in_grid.x;
        const uint vhalf = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint tid = sid * 32u + lane;

        threadgroup float S_tg[64 * 128];
        for (uint i = tid; i < 64u * 128u; i += 128u) {
          S_tg[i] = S_in[(hv * 128u + vhalf * 64u) * 128u + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> St(S_tg, dextents<int32_t, 2>(128, 64));
        _Pragma("clang loop unroll(disable)")
        for (int ch = 0; ch < NCH; ++ch) {
          const uint base_t = (hv * uint(T_STEPS) + uint(ch) * 64u) * 128u;
          {
            constexpr auto desc_v = matmul2d_descriptor(
                64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc_v, execution_simdgroups<4>> op_v;
            tensor<device float, dextents<int32_t, 2>, tensor_inline> Wt(
                const_cast<device float*>(W) + base_t, dextents<int32_t, 2>(128, 64));
            auto w0 = Wt.template slice<64, 64>(0, 0);
            auto s0 = St.template slice<64, 64>(0, 0);
            auto acc = op_v.template get_destination_cooperative_tensor<decltype(w0), decltype(s0), float>();
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            op_v.run(w0, s0, acc);
            auto w1 = Wt.template slice<64, 64>(64, 0);
            auto s1 = St.template slice<64, 64>(64, 0);
            op_v.run(w1, s1, acc);
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
              if (acc.is_valid_element(i)) {
                const auto at = acc.get_multidimensional_index(i);
                const uint idx = base_t + uint(at[1]) * 128u + vhalf * 64u + uint(at[0]);
                V_new[idx] = U[idx] - acc[i];
              }
            }
            tensor<device float, dextents<int32_t, 2>, tensor_inline> Qt(
                const_cast<device float*>(Q_dec) + base_t, dextents<int32_t, 2>(128, 64));
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            auto q0 = Qt.template slice<64, 64>(0, 0);
            op_v.run(q0, s0, acc);
            auto q1 = Qt.template slice<64, 64>(64, 0);
            op_v.run(q1, s1, acc);
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
              if (acc.is_valid_element(i)) {
                const auto at = acc.get_multidimensional_index(i);
                const uint idx = base_t + uint(at[1]) * 128u + vhalf * 64u + uint(at[0]);
                Y_inter[idx] = acc[i];
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
          {
            const float dec = g_chunk[hv * uint(NCH) + uint(ch)];
            constexpr auto desc_s = matmul2d_descriptor(
                64, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc_s, execution_simdgroups<4>> op_s;
            tensor<device float, dextents<int32_t, 2>, tensor_inline> Vt(
                V_new + base_t, dextents<int32_t, 2>(128, 64));
            tensor<device float, dextents<int32_t, 2>, tensor_inline> Kt(
                const_cast<device float*>(K_dec) + base_t, dextents<int32_t, 2>(128, 64));
            auto v0 = Vt.template slice<64, 64>(int(vhalf) * 64, 0);
            auto k0 = Kt.template slice<128, 64>(0, 0);
            auto acc_s = op_s.template get_destination_cooperative_tensor<decltype(v0), decltype(k0), float>();
            for (uint16_t i = 0; i < acc_s.get_capacity(); ++i) {
              if (acc_s.is_valid_element(i)) {
                const auto at = acc_s.get_multidimensional_index(i);
                acc_s[i] = dec * S_tg[uint(at[1]) * 128u + uint(at[0])];
              }
            }
            op_s.run(v0, k0, acc_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint16_t i = 0; i < acc_s.get_capacity(); ++i) {
              if (acc_s.is_valid_element(i)) {
                const auto at = acc_s.get_multidimensional_index(i);
                S_tg[uint(at[1]) * 128u + uint(at[0])] = acc_s[i];
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < 64u * 128u; i += 128u) {
          S_out[(hv * 128u + vhalf * 64u) * 128u + i] = S_tg[i];
        }
        """

    private static let outSource = """
        const uint hv = threadgroup_position_in_grid.x;
        const uint hk = hv >> 1u;
        const uint ch = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint tid = sid * 32u + lane;
        const uint t0 = ch * 64u;

        threadgroup float G_tg[64];
        threadgroup float QK_tg[64 * 64];
        threadgroup float Q_tg[64 * 16];
        threadgroup float K_tg[64 * 16];

        if (tid < 64u) G_tg[tid] = g_cum[(hv * uint(NCH) + ch) * 64u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
          constexpr auto desc_qk = matmul2d_descriptor(
              64, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
          matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Qt(Q_tg, dextents<int32_t, 2>(16, 64));
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Kt(K_tg, dextents<int32_t, 2>(16, 64));
          auto qs0 = Qt.template slice<16, 64>(0, 0);
          auto ks0 = Kt.template slice<16, 64>(0, 0);
          auto aqk = op_qk.template get_destination_cooperative_tensor<decltype(qs0), decltype(ks0), float>();
          for (uint16_t i = 0; i < aqk.get_capacity(); ++i) aqk[i] = 0.0f;
          for (int kh = 0; kh < 8; ++kh) {
            for (uint i = tid; i < 64u * 16u; i += 128u) {
              const uint r = i >> 4u, c = i & 15u;
              const uint idx = ((t0 + r) * 16u + hk) * 128u + uint(kh) * 16u + c;
              Q_tg[i] = float(Q_in[idx]);
              K_tg[i] = float(K_in[idx]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto qs = Qt.template slice<16, 64>(0, 0);
            auto ks = Kt.template slice<16, 64>(0, 0);
            op_qk.run(qs, ks, aqk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          for (uint16_t i = 0; i < aqk.get_capacity(); ++i) {
            if (aqk.is_valid_element(i)) {
              const auto at = aqk.get_multidimensional_index(i);
              const uint r = uint(at[1]), c = uint(at[0]);
              QK_tg[r * 64u + c] = (c <= r) ? (aqk[i] * exp(G_tg[r] - G_tg[c])) : 0.0f;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
          tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> QKt(QK_tg, dextents<int32_t, 2>(64, 64));
          constexpr auto desc_y = matmul2d_descriptor(
              64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
          matmul2d<desc_y, execution_simdgroups<4>> op_y;
          const uint base_t = (hv * uint(T_STEPS) + t0) * 128u;
          tensor<device float, dextents<int32_t, 2>, tensor_inline> Vnt(
              const_cast<device float*>(V_new) + base_t, dextents<int32_t, 2>(128, 64));
          for (int vh = 0; vh < 2; ++vh) {
            auto qks = QKt.template slice<64, 64>(0, 0);
            auto vns = Vnt.template slice<64, 64>(vh * 64, 0);
            auto ay = op_y.template get_destination_cooperative_tensor<decltype(qks), decltype(vns), float>();
            op_y.run(qks, vns, ay);
            for (uint16_t i = 0; i < ay.get_capacity(); ++i) {
              if (ay.is_valid_element(i)) {
                const auto at = ay.get_multidimensional_index(i);
                const uint r = uint(at[1]), c = uint(vh) * 64u + uint(at[0]);
                Y_out[((t0 + r) * 32u + hv) * 128u + c] = bfloat(Y_inter[base_t + r * 128u + c] + ay[i]);
              }
            }
          }
        }
        """
}
