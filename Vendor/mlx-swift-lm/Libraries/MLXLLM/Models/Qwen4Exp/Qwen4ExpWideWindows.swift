// Qwen4ExpWideWindows.swift — Wide GDN deferred step (W=32, 24 KiB TGP) & helpers.
import Foundation; import MLX; import MLXLMCommon; import MLXNN
enum Qwen4ExpWideWindows {
    static let widths = [32]
    static let supportedWidths = [32, 64, 96]
    static func isWideWidth(_ w: Int) -> Bool { w == 32 || w == 64 || w == 96 }
    static let gdnEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GDN")
    static let headEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HEAD")
    static let dvSplitMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DVSPLIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["force", "4", "8", "8r2"].contains(r ?? "") { return r! }
        return ["0", "false", "off", "no"].contains(r ?? "") ? "off" : "race"
    }()
    static let foldWarmEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FOLD_WARM")
    static func edited(_ text: String, _ edits: [(String, String)]) -> String? {
        var o = text
        for (a, b) in edits { guard o.components(separatedBy: a).count == 2 else { return nil }; o = o.replacingOccurrences(of: a, with: b) }
        return o
    }
    static func report(_ w: String, _ r: String) { FileHandle.standardError.write(Data("[qwen4-wide-windows] \(w): \(r)\n".utf8)) }
    static func bitEqual(_ lhs: [MLXArray], _ rhs: [MLXArray]) throws -> Bool {
        guard lhs.count == rhs.count, !lhs.isEmpty else { return false }
        var cs = [MLXArray]()
        for (a, b) in zip(lhs, rhs) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let bt: DType = a.dtype.size == 2 ? .uint16 : (a.dtype.size == 1 ? .uint8 : .uint32)
            cs.append(all(a.view(dtype: bt) .== b.view(dtype: bt)))
        }
        try checkedEval(cs); return cs.allSatisfy { $0.item(Bool.self) }
    }
}

extension Qwen4ExpGDNDeferred {
    static func wideSource(normLoop: Bool) -> String? {
        guard let pair = Qwen4ExpGDNPackedWindow.pairSource() else { return nil }
        var edits: [(String, String)] = [
            ("S == 8", "S >= 8 && S <= 32"),
            ("threadgroup V ty[S * NSG];", "threadgroup V* ty = tv;"),
            (
                """
                if (sg < 3 * uint(S)) {
                  const int s = int(sg / 3);
                  const uint which = sg % 3;
                """,
                """
                for (uint job = sg; job < 3 * uint(S); job += NSG) {
                  const int s = int(job / 3);
                  const uint which = job % 3;
                """
            ),
            (
                "*(device V*)(tape + (sg * HV + hv) * D + 4 * lane) = x;",
                "*(device V*)(tape + (job * HV + hv) * D + 4 * lane) = x;"
            ),
        ]
        if normLoop {
            edits += [
                (
                    """
                    const uint norm_s = sg - (NSG - 1 - S);
                    V w_pre;
                    float gate[4];
                    if (norm_s < uint(S)) {
                      const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2]
                          + 4 * lane * zg_strides[3], zg_strides[3]);
                      w_pre = qwen4_gdn_read4(nw + 4 * lane * nw_strides[0], nw_strides[0]);
                      for (int i = 0; i < 4; ++i) {
                        gate[i] = Qwen4StepSigmoid()(static_cast<float>(z[i]));
                      }
                    }

                    """, ""
                ),
                (
                    """
                    if (norm_s < uint(S)) {
                      const V vals
                    """,
                    """
                    for (uint norm_s = sg; norm_s < uint(S); norm_s += NSG) {
                      V w_pre;
                      float gate[4];
                      {
                        const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2]
                            + 4 * lane * zg_strides[3], zg_strides[3]);
                        w_pre = qwen4_gdn_read4(nw + 4 * lane * nw_strides[0], nw_strides[0]);
                        for (int i = 0; i < 4; ++i) {
                          gate[i] = Qwen4StepSigmoid()(static_cast<float>(z[i]));
                        }
                      }
                    {
                      const V vals
                    """
                ),
            ]
        }
        guard let out = Qwen4ExpWideWindows.edited(pair, edits) else { return nil }
        return normLoop ? out + "\n}\n" : out
    }

    private static let wideKernels: [Int: MLXFast.MLXFastKernel] = {
        var out: [Int: MLXFast.MLXFastKernel] = [:]
        for rows in Qwen4ExpWideWindows.widths {
            guard let source = wideSource(normLoop: rows > 31) else { continue }
            out[rows] = MLXFast.metalKernel(
                name: "qwen4_gdn_window_step_deferred_wide\(rows)",
                inputNames: ["qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs", "nw", "eps"],
                outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums"],
                source: source, header: Qwen4ExpGDNPackedWindow.header, ensureRowContiguous: false)
        }
        return out
    }()

    // MARK: - 4/8-way dv-split (0 B spill, 2.2-4.7 KiB TGP, 128-256 TGs)
    struct DVSplitCfg: Hashable {
        let label: String
        let nsg: Int
        let rps: Int
        let chunk: Int
        var sliceRows: Int { nsg * rps }
        var nslices: Int { 128 / sliceRows }
    }
    static let dvSplitConfigs: [DVSplitCfg] = [
        .init(label: "4", nsg: 8, rps: 4, chunk: 8),
        .init(label: "8", nsg: 4, rps: 4, chunk: 8),
        .init(label: "8r2", nsg: 8, rps: 2, chunk: 8),
    ]

    static func dvSplitStepSource(nsg: Int = 8, rps: Int = 4, chunk: Int = 8) -> String {
        let sliceRows = nsg * rps
        return """
        static_assert(HK == 16 && HV == 32 && C == 8192 && RPS == \(rps) && (S == 8 || S == 32 || S == 64 || S == 96), "dv split");
        constexpr int D = 128, n_per_t = 4, CHUNK = \(chunk);
        constexpr uint NSG = \(nsg), SLICE_ROWS = \(sliceRows)u;
        using V = metal::vec<T, 4>;
        using VR = metal::vec<T, RPS>;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint y_slice = threadgroup_position_in_grid.y, hv = threadgroup_position_in_grid.z;
        const uint hk = hv / uint(HV / HK), bb = 0, dk_idx = lane, dv_base = y_slice * SLICE_ROWS;
        threadgroup V tq[CHUNK * 32];
        threadgroup V tk[CHUNK * 32];
        threadgroup T tv[CHUNK * \(sliceRows)];
        threadgroup float tg_g[CHUNK];
        threadgroup float tg_beta[CHUNK];
        float state_rows[RPS][n_per_t];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = dv_base + sg * uint(RPS) + uint(r);
          \(Qwen4ExpGDNFusedStep.vecStateLoad)
        }
        float state[RPS][n_per_t];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) _Pragma("clang loop unroll(full)") for (int i = 0; i < n_per_t; ++i) state[r][i] = state_rows[r][i];
        for (int s0 = 0; s0 < S; s0 += CHUNK) {
          if (s0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint job = sg; job < 3u * uint(CHUNK); job += NSG) {
            const int sl = int(job / 3u), s = s0 + sl;
            const uint which = job % 3u;
            if (which == 2u && y_slice > 0u && lane >= (SLICE_ROWS / 4u)) continue;
            const uint ch_off = (which == 2u && y_slice > 0u) ? (dv_base + 4u * lane) : (4u * lane);
            const uint channel = (which == 0u ? hk : (which == 1u ? HK + hk : 2u * HK + hv)) * D + ch_off;
            const bool write_conv = (y_slice == 0u) && (which == 2u || (hv % uint(HV / HK)) == 0u);
            V rows[4];
            for (int tap = 0; tap < 4; ++tap) {
              const int j = s + tap;
              rows[tap] = j < 3
                  ? qwen4_gdn_read4(st + j * st_strides[1] + channel * st_strides[2], st_strides[2])
                  : qwen4_gdn_read4(qkv + (j - 3) * qkv_strides[1] + channel * qkv_strides[2], qkv_strides[2]);
              if (write_conv && tap != 0) {
                *(device V*)(conv_stack + (s * 3 + tap - 1) * C + channel) = rows[tap];
              }
            }
            V x;
            for (int i = 0; i < 4; ++i) {
              const V w = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
              float acc = 0.0;
              for (int tap = 0; tap < 4; ++tap) {
                acc += static_cast<float>(rows[tap][i]) * w[tap];
              }
              const T conv = static_cast<T>(acc);
              const T sig = Qwen4StepConvSigmoid()(conv);
              x[i] = conv * sig;
            }
            if (which != 2u) {
              T total = static_cast<T>(0);
              for (int i = 0; i < 4; ++i) {
                const T squared = x[i] * x[i];
                total = squared + total;
              }
              total = static_cast<T>(simd_sum(static_cast<float>(total)));
              total = static_cast<T>(0) + total;
              const T shifted = total + static_cast<T>(1e-6f);
              const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
              const T scale = qs[0];
              for (int i = 0; i < 4; ++i) {
                T yv = x[i] * inv;
                if (which == 0u) yv = yv * scale;
                x[i] = yv;
              }
            }
            if (which == 0u) tq[sl * 32 + int(lane)] = x;
            else if (which == 1u) tk[sl * 32 + int(lane)] = x;
            else if (lane < (SLICE_ROWS / 4u)) {
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) tv[sl * int(SLICE_ROWS) + int(4u * lane) + i] = x[i];
            }
            if (y_slice == 0u) *(device V*)(tape + ((uint(s) * 3u + which) * HV + hv) * D + 4u * lane) = x;
          }
          if (sg == NSG - 1u && lane < uint(CHUNK)) {
            const uint sl = lane, s = uint(s0) + sl;
            const T av = ga[s * ga_strides[1] + hv * ga_strides[2]];
            const T bv = gb[s * gb_strides[1] + hv * gb_strides[2]];
            const T sp = Qwen4StepLogAddExp()(av + dtb[hv * dtb_strides[0]], static_cast<T>(0));
            const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
            const float g = metal::precise::exp(decay * static_cast<float>(sp));
            const float beta = static_cast<float>(Qwen4StepSigmoid()(bv));
            tg_g[sl] = g; tg_beta[sl] = beta;
            if (y_slice == 0u) { tape_gb[(s * HV + hv) * 2] = g; tape_gb[(s * HV + hv) * 2 + 1] = beta; }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (int sl = 0; sl < CHUNK; ++sl) {
            const float g_v = tg_g[sl], beta_v = tg_beta[sl];
            const V k_vec = tk[sl * 32 + int(lane)], q_vec = tq[sl * 32 + int(lane)];
            VR result;
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RPS; ++r) {
              const float v_s = static_cast<float>(tv[sl * int(SLICE_ROWS) + int(sg * uint(RPS)) + r]);
              float kv_mem = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kv_comp = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] * g_v;
                  auto prod = state[r][i] * k_vec[i];
                  auto corr = prod - kv_comp;
                  auto next_s = kv_mem + corr;
                  kv_comp = (next_s - kv_mem) - corr;
                  kv_mem = next_s;
                }
              }
              kv_mem = simd_sum(kv_mem);
              const auto delta = (v_s - kv_mem) * beta_v;
              float out = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < n_per_t; ++i) { state[r][i] = state[r][i] + k_vec[i] * delta; out += state[r][i] * q_vec[i]; }
              result[r] = static_cast<T>(simd_sum(out));
            }
            if (lane == 0u) *(device VR*)(y_raw + (uint(s0 + sl) * HV + hv) * D + dv_base + sg * uint(RPS)) = result;
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = dv_base + sg * uint(RPS) + uint(r);
          device float* o_state = state_final + (hv * D + dv_row) * D;
          \(Qwen4ExpGDNFusedStep.vecStateStore)
        }
        """
    }

    static func dvSplitNormSumsSource() -> String {
        """
        constexpr int D = 128;
        using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup;
        const uint norm_s = threadgroup_position_in_grid.y;
        const uint hv = threadgroup_position_in_grid.z;
        const V vals = *(const device V*)(y_raw + (norm_s * HV + hv) * D + 4u * lane);
        const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2] + 4u * lane * zg_strides[3], zg_strides[3]);
        const V w_pre = qwen4_gdn_read4(nw + 4u * lane * nw_strides[0], nw_strides[0]);
        float thread_x[4], acc = 0.0f;
        for (int i = 0; i < 4; ++i) { thread_x[i] = vals[i]; acc += thread_x[i] * thread_x[i]; }
        acc = simd_sum(acc);
        acc = simd_sum(lane == 0u ? acc : 0.0f);
        const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
        V result;
        for (int i = 0; i < 4; ++i) {
          const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
          result[i] = static_cast<T>(Qwen4StepSigmoid()(static_cast<float>(z[i])) * static_cast<float>(normed));
        }
        *(device V*)(y + (norm_s * HV + hv) * D + 4u * lane) = result;
        float s0 = 0.0f;
        for (int i = 0; i < 4; ++i) s0 += static_cast<float>(result[i]);
        const float v0 = simd_shuffle_down(static_cast<float>(result[0]), 1);
        const float v1 = simd_shuffle_down(static_cast<float>(result[1]), 1);
        const float v2 = simd_shuffle_down(static_cast<float>(result[2]), 1);
        const float v3 = simd_shuffle_down(static_cast<float>(result[3]), 1);
        if ((lane & 1u) == 0u) {
          s0 = (((s0 + v0) + v1) + v2) + v3;
          y_sums[(norm_s * HV + hv) * (D / 8) + (lane >> 1u)] = s0;
        }
        """
    }

    private static let dvSplitStepKernels: [DVSplitCfg: MLXFast.MLXFastKernel] = {
        var out = [DVSplitCfg: MLXFast.MLXFastKernel]()
        for cfg in dvSplitConfigs {
            out[cfg] = MLXFast.metalKernel(
                name: "qwen4_gdn_dvsplit_step_\(cfg.label)",
                inputNames: ["qkv", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs"],
                outputNames: ["y_raw", "conv_stack", "state_final", "tape", "tape_gb"],
                source: dvSplitStepSource(nsg: cfg.nsg, rps: cfg.rps, chunk: cfg.chunk),
                header: Qwen4ExpGDNPackedWindow.header, ensureRowContiguous: false)
        }
        return out
    }()

    private static let dvSplitNormKernel: MLXFast.MLXFastKernel = {
        MLXFast.metalKernel(
            name: "qwen4_gdn_dvsplit_norm_sums",
            inputNames: ["y_raw", "zg", "nw", "eps"],
            outputNames: ["y", "y_sums"],
            source: dvSplitNormSumsSource(), header: Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    private struct DVSplitKey: Hashable { let rows: Int; let cfg: DVSplitCfg }
    nonisolated(unsafe) private static var dvSplitCache: [DVSplitKey: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch)] = [:]
    nonisolated(unsafe) private static var dvSplitSelected: [Int: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch)] = [:]

    private static func dvSplitPair(rows: Int, cfg: DVSplitCfg, hk: Int, hv: Int, ch: Int, rps: Int) -> (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch)? {
        guard rps == 4, (rows == 8 || rows == 32 || rows == 64 || rows == 96), Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps),
            let k = dvSplitStepKernels[cfg] else { return nil }
        let key = DVSplitKey(rows: rows, cfg: cfg)
        return wideLock.withLock {
            if let c = dvSplitCache[key] { return c }
            let st = k.prepare(
                template: [("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv), ("C", ch), ("S", rows), ("RPS", cfg.rps)],
                grid: (32 * cfg.nsg, cfg.nslices, hv), threadGroup: (32 * cfg.nsg, 1, 1),
                outputShapes: [[1, rows, hv, 128], [1, rows, 3, ch], [1, hv, 128, 128], [1, rows, 3, hv, 128], [1, rows, hv, 2]],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
            let nm = dvSplitNormKernel.prepare(
                template: [("T", MLX.DType.bfloat16), ("HV", hv)],
                grid: (32, rows, hv), threadGroup: (32, 1, 1),
                outputShapes: [[1, rows, hv, 128], [rows * hv * 16]],
                outputDTypes: [.bfloat16, .float32])
            let pair = (st, nm)
            dvSplitCache[key] = pair; return pair
        }
    }

    private static func runDVSplitPair(
        _ pair: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch),
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray
    ) -> [MLXArray]? {
        let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        let st = pair.step([qkv, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias, qS.reshaped([1])])
        guard st.count == 5 else { return nil }
        let nm = pair.norm([st[0], z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
        guard nm.count == 2 else { return nil }
        // [y, conv_stack, state_final, tape, tape_gb, y_sums]
        return [nm[0], st[1], st[2], st[3], st[4], nm[1]]
    }

    static func runDVSplit(
        rows: Int, _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray
    ) -> [MLXArray]? {
        guard let pair = wideLock.withLock({ dvSplitSelected[rows] }) else { return nil }
        return runDVSplitPair(pair, gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm)
    }

    static func prepareDVSplit(
        rows: Int, _ gdn: Qwen35GatedDeltaNet, stock: (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) -> [MLXArray]?
    ) {
        wideLock.withLock { _ = dvSplitSelected.removeValue(forKey: rows) }
        let mode = Qwen4ExpWideWindows.dvSplitMode
        guard mode != "off", Qwen4ExpGDNPackedWindow.covers(hk: gdn.numKHeads, hv: gdn.numVHeads, rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        else { return }
        let hv = gdn.numVHeads, ch = gdn.convDim, rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let cfgs = ["4", "8", "8r2"].contains(mode) ? dvSplitConfigs.filter { $0.label == mode } : dvSplitConfigs
        var inputs = [(MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, [MLXArray])]()
        let inputsOK = (try? withError { error -> Bool in
            for (i, sc) in [(Float(1), Float(0.1)), (Float(4), Float(1)), (Float(0.05), Float(0))].enumerated() {
                func rnd(_ sh: [Int], _ k: Int, _ f: Float) -> MLXArray {
                    MLXRandom.normal(sh, key: MLXRandom.key(UInt64(0x4456_0000 + rows * 64 + i * 8 + k))) * f
                }
                let end = ch + hv * 128
                let p = rnd([1, rows, end + 2 * hv], 1, sc.0).asType(.bfloat16)
                let cv = rnd([1, 3, ch], 2, sc.0).asType(.bfloat16), ssm = rnd([1, hv, 128, 128], 3, sc.1).asType(.float32)
                try checkedEval([p, cv, ssm])
                let qkv = p[0..., 0..., 0 ..< ch], z = p[0..., 0..., ch ..< end].reshaped(1, rows, hv, 128)
                let b = p[0..., 0..., end ..< (end + hv)], a = p[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                guard let want = stock(qkv, z, a, b, cv, ssm) else { return false }
                try checkedEval(want); try error.check()
                inputs.append((qkv, z, a, b, cv, ssm, want))
            }
            return true
        }) ?? false
        guard inputsOK, let rc = inputs.first else {
            Qwen4ExpWideWindows.report("gdn dv-split S=\(rows)", "stock ref failed, off"); return
        }
        var bestPair: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch)? = nil
        var bestLabel = "stock"
        var notes = [String]()
        func timed(_ pair: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch)?) -> Double? {
            func chain(_ iters: Int) -> MLXArray? {
                var s = rc.5
                for _ in 0 ..< iters {
                    let o = pair.map { runDVSplitPair($0, gdn, qkv: rc.0, z: rc.1, a: rc.2, b: rc.3, convState: rc.4, ssm: s) }
                        ?? stock(rc.0, rc.1, rc.2, rc.3, rc.4, s)
                    guard let o, o.count == 6 else { return nil }
                    s = o[2]
                }
                return s
            }
            guard let w = chain(rows >= 64 ? 2 : 4), (try? checkedEval(w)) != nil, let x = chain(rows >= 64 ? 8 : 24) else { return nil }
            let t0 = DispatchTime.now().uptimeNanoseconds
            guard (try? checkedEval(x)) != nil else { return nil }
            return Double(DispatchTime.now().uptimeNanoseconds - t0)
        }
        func race(
            _ cand: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch),
            against inc: (step: MLXFast.MLXFastKernel.Launch, norm: MLXFast.MLXFastKernel.Launch)?
        ) -> Double? {
            guard timed(cand) != nil, timed(inc) != nil else { return nil }
            var rs = [Double]()
            for t in 0 ..< 16 {
                let sf = t % 2 == 1
                guard let a = timed(sf ? cand : inc), let b = timed(sf ? inc : cand) else { return nil }
                rs.append(sf ? a / max(b, 1) : b / max(a, 1))
            }
            return rs.sorted()[8]
        }
        for cfg in cfgs {
            guard let pair = dvSplitPair(rows: rows, cfg: cfg, hk: gdn.numKHeads, hv: hv, ch: ch, rps: rps) else { continue }
            var diffMsg = ""
            let exact: Bool
            do {
                exact = try withError { error -> Bool in
                    for (i, inp) in inputs.enumerated() {
                        guard let got = runDVSplitPair(pair, gdn, qkv: inp.0, z: inp.1, a: inp.2, b: inp.3, convState: inp.4, ssm: inp.5)
                        else { diffMsg = "nil i=\(i)"; return false }
                        if !(try Qwen4ExpWideWindows.bitEqual(inp.6, got)) {
                            let names = ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums"]
                            var bad = [String]()
                            for k in 0 ..< min(inp.6.count, got.count) {
                                if !((try? Qwen4ExpWideWindows.bitEqual([inp.6[k]], [got[k]])) ?? false) {
                                    let d = max(abs(inp.6[k].asType(.float32) - got[k].asType(.float32))).item(Float.self)
                                    bad.append("\(names[k])(\(d))")
                                }
                            }
                            diffMsg = "i=\(i):\(bad.joined(separator: ","))"
                            return false
                        }
                        if rows >= 64, i == 0 {
                            let ks = rows == 64 ? [17, 31, 32, 49, 63] : [17, 31, 32, 49, 63, 64, 80, 95]
                            let wf = ks.map { fold(base: inp.5, tape: inp.6[3], tapeGB: inp.6[4], keep: $0, valueHeads: hv) }
                            let gf = ks.map { fold(base: inp.5, tape: got[3], tapeGB: got[4], keep: $0, valueHeads: hv) }
                            if !(try Qwen4ExpWideWindows.bitEqual(wf, gf)) { diffMsg = "fold"; return false }
                        }
                        try error.check()
                    }
                    return true
                }
            } catch {
                diffMsg = "THREW:\(error)"; exact = false
            }
            guard exact else { notes.append("\(cfg.label)=MISMATCH(\(diffMsg))"); continue }
            if mode == "force" || mode == cfg.label {
                bestPair = pair; bestLabel = cfg.label; notes.append("\(cfg.label)=forced"); break
            }
            guard let ratio = race(pair, against: bestPair) else { notes.append("\(cfg.label)=race-err"); continue }
            let cut = bestPair == nil ? 0.985 : 0.99
            if ratio < cut {
                notes.append(String(format: "%@=%.4f(vs %@)*", cfg.label, ratio, bestLabel))
                bestPair = pair; bestLabel = cfg.label
            } else {
                notes.append(String(format: "%@=%.4f(vs %@)", cfg.label, ratio, bestLabel))
            }
        }
        if let bestPair { wideLock.withLock { dvSplitSelected[rows] = bestPair } }
        Qwen4ExpWideWindows.report("gdn dv-split S=\(rows)", "\(notes.joined(separator: ", ")) -> \(bestLabel)")
    }

    private static let wideLock = NSLock()
    nonisolated(unsafe) private static var wideLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var wideRows: Set<Int> = []
    static var wideVerifiedRows: Set<Int> { wideLock.withLock { wideRows } }
    static var wide96Ready: Bool { supports(positions: 64) && supports(positions: 96) }
    static func supports(positions: Int) -> Bool { positions <= 16 || wideVerifiedRows.contains(positions) }

    static func sliceReplaySSM(
        starts: [MLXArray], steps: [Step], keep: Int, valueHeads: Int
    ) -> MLXArray {
        if keep <= 0 { return starts[0] }
        let si = keep / 32, lk = keep % 32
        if lk == 0 { return steps[si - 1].stateFinal }
        return fold(base: starts[si], tape: steps[si].tape, tapeGB: steps[si].tapeGB, keep: lk, valueHeads: valueHeads)
    }

    static func wideStepSliced(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, checking: Bool = false
    ) -> (steps: [Step], starts: [MLXArray], normed: MLXArray, normedSums: MLXArray)? {
        let rows = qkv.ndim == 3 ? qkv.dim(1) : 0, ch = gdn.convDim
        guard rows == 64 || rows == 96, checking || (wideVerifiedRows.contains(rows) && wideVerifiedRows.contains(32))
        else { return nil }
        let slices = rows / 32
        var steps = [Step](), starts = [MLXArray](), normeds = [MLXArray](), sums = [MLXArray]()
        steps.reserveCapacity(slices); starts.reserveCapacity(slices)
        var curConv = convState, curSSM = ssm
        for s in 0 ..< slices {
            let r = (32 * s) ..< (32 * s + 32)
            guard let one = wideStep(
                gdn, qkv: qkv[0..., r], z: z[0..., r], a: a[0..., r], b: b[0..., r],
                convState: curConv, ssm: curSSM, checking: checking)
            else { return nil }
            starts.append(curSSM); steps.append(one.step); normeds.append(one.step.normed); sums.append(one.normedSums)
            curConv = one.step.convStack.reshaped(32, 3, ch)[31 ..< 32]; curSSM = one.step.stateFinal
        }
        return (steps, starts, concatenated(normeds, axis: 1), concatenated(sums, axis: 0))
    }

    private static func wideLaunch(rows: Int, hk: Int, hv: Int, channels: Int, rps: Int) -> MLXFast.MLXFastKernel.Launch? {
        guard let kernel = wideKernels[rows] else { return nil }
        return wideLock.withLock {
            if let c = wideLaunches[rows] { return c }
            let b = kernel.prepare(
                template: [("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv), ("C", channels), ("S", rows), ("RPS", rps)],
                grid: (1024, 1, hv), threadGroup: (1024, 1, 1),
                outputShapes: [[1, rows, hv, 128], [1, rows, 3, channels], [1, hv, 128, 128], [1, rows, 3, hv, 128], [1, rows, hv, 2], [rows * hv * 16]],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .float32])
            wideLaunches[rows] = b; return b
        }
    }

    static func wideStep(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, checking: Bool = false
    ) -> (step: Step, normedSums: MLXArray)? {
        let rows = qkv.ndim == 3 ? qkv.dim(1) : 0, hk = gdn.numKHeads, hv = gdn.numVHeads
        if rows == 64 || rows == 96 {
            if !checking, wideVerifiedRows.contains(rows),
                let ds = runDVSplit(rows: rows, gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm)
            {
                return (Step(normed: ds[0], convStack: ds[1], stateFinal: ds[2], tape: ds[3], tapeGB: ds[4]), ds[5])
            }
            guard let sl = wideStepSliced(gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm, checking: checking)
            else { return nil }
            return (Step(normed: sl.normed, convStack: concatenated(sl.steps.map(\.convStack), axis: 1),
                         stateFinal: sl.steps.last!.stateFinal, tape: concatenated(sl.steps.map(\.tape), axis: 1),
                         tapeGB: concatenated(sl.steps.map(\.tapeGB), axis: 1)), sl.normedSums)
        }
        let ch = gdn.convDim, rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        guard Qwen4ExpWideWindows.widths.contains(rows), checking || wideVerifiedRows.contains(rows),
            Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps), qkv.shape == [1, rows, ch],
            convState.shape == [1, 3, ch], convState.dtype == .bfloat16, ssm.shape == [1, hv, 128, 128],
            ssm.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: gdn.conv1d.weight, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: qS, normWeight: gdn.norm.weight, keyHeads: hk,
                valueHeads: hv, wide: true),
            let launch = wideLaunch(rows: rows, hk: hk, hv: hv, channels: ch, rps: rps)
        else { return nil }
        let o: [MLXArray]
        if let ds = runDVSplit(rows: rows, gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm) {
            o = ds
        } else {
            o = launch([qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                        qS.reshaped([1]), gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
        }
        guard o.count == 6 else { return nil }
        return (Step(normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4]), o[5])
    }

    static func prepareWide(_ gdn: Qwen35GatedDeltaNet, vectorState: Bool) {
        wideLock.withLock { wideRows = [] }
        guard Qwen4ExpWideWindows.gdnEnabled, verified, vectorState else { return }
        let hk = gdn.numKHeads, hv = gdn.numVHeads, ch = gdn.convDim
        let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        var passed = Set<Int>()
        for rows in [32, 64, 96] {
            if rows > 32, !passed.contains(32) { continue }
            let ok = (try? withError { error -> Bool in
                for (i, sc) in [(Float(1), Float(0.1)), (Float(4), Float(1)), (Float(0.05), Float(0))].enumerated() {
                    func rnd(_ sh: [Int], _ k: Int, _ f: Float) -> MLXArray {
                        MLXRandom.normal(sh, key: MLXRandom.key(UInt64((rows == 32 ? 0x5744_0000 : 0x5744_8000) + rows * 64 + i * 8 + k))) * f
                    }
                    let end = ch + hv * 128
                    let p = rnd([1, rows, end + 2 * hv], 1, sc.0).asType(.bfloat16)
                    let cv = rnd([1, 3, ch], 2, sc.0).asType(.bfloat16), st = rnd([1, hv, 128, 128], 3, sc.1).asType(.float32)
                    try checkedEval([p, cv, st])
                    let qkv = p[0..., 0..., 0 ..< ch], z = p[0..., 0..., ch ..< end].reshaped(1, rows, hv, 128)
                    let b = p[0..., 0..., end ..< (end + hv)], a = p[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                    let gotSteps: [Step], gotStarts: [MLXArray], gotNorm: MLXArray, gotSums: MLXArray
                    let gotConv: MLXArray, gotTape: MLXArray, gotGB: MLXArray, gotFinal: MLXArray
                    let convStacks: [MLXArray]
                    if rows == 32 {
                        guard let wide = wideStep(gdn, qkv: qkv, z: z, a: a, b: b, convState: cv, ssm: st, checking: true) else { return false }
                        gotSteps = [wide.step]; gotStarts = [st]; gotNorm = wide.step.normed; gotSums = wide.normedSums
                        gotConv = wide.step.convStack; gotTape = wide.step.tape; gotGB = wide.step.tapeGB; gotFinal = wide.step.stateFinal
                        convStacks = [gotConv.reshaped(32, 3, ch)]
                    } else {
                        guard let sl = wideStepSliced(gdn, qkv: qkv, z: z, a: a, b: b, convState: cv, ssm: st, checking: true) else { return false }
                        gotSteps = sl.steps; gotStarts = sl.starts; gotNorm = sl.normed; gotSums = sl.normedSums
                        gotConv = concatenated(sl.steps.map(\.convStack), axis: 1); gotTape = concatenated(sl.steps.map(\.tape), axis: 1)
                        gotGB = concatenated(sl.steps.map(\.tapeGB), axis: 1); gotFinal = sl.steps.last!.stateFinal
                        convStacks = sl.steps.map { $0.convStack.reshaped(32, 3, ch) }
                    }
                    var chained = [Step](), starts = [MLXArray](), c = cv, s = st
                    for w in 0 ..< rows / 4 {
                        let r = (4 * w) ..< (4 * w + 4)
                        guard let one = step(qkv: qkv[0..., r], z: z[0..., r], a: a[0..., r], b: b[0..., r],
                            convState: c, convWeight: gdn.conv1d.weight, ssm: s, aLog: gdn.aLog, dtBias: gdn.dtBias,
                            qScale: qS, normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true)
                        else { return false }
                        starts.append(s); chained.append(one); c = one.convStack.reshaped(4, 3, ch)[3 ..< 4]; s = one.stateFinal
                    }
                    try error.check()
                    let refConv = concatenated(chained.map(\.convStack), axis: 1)
                    var want = [concatenated(chained.map(\.normed), axis: 1), refConv,
                                s, concatenated(chained.map(\.tape), axis: 1), concatenated(chained.map(\.tapeGB), axis: 1)]
                    var got = [gotNorm, gotConv, gotFinal, gotTape, gotGB]
                    var sums = [MLXArray]()
                    for h in 0 ..< rows / 8 {
                        guard let ref = Qwen4ExpVerifyTile8.referenceLaneSums(gotNorm[0..., (8 * h) ..< (8 * h + 8)].reshaped(1, 8, -1)) else { return false }
                        sums.append(ref)
                    }
                    want.append(concatenated(sums, axis: 0)); got.append(gotSums)
                    let checkedKeeps = rows == 32 ? [1, 3, 4, 5, 8, 11, rows - 4, rows - 1]
                        : (rows == 64 ? [0, 17, 31, 32, 49, 63] : [0, 17, 31, 32, 49, 63, 64, 80, 95])
                    let refConvFlat = refConv.reshaped(rows, 3, ch)
                    for keep in checkedKeeps {
                        let w = keep / 4
                        want.append(keep == 0 ? st : (keep % 4 == 0 ? starts[w] : fold(base: starts[w], tape: chained[w].tape, tapeGB: chained[w].tapeGB, keep: keep % 4, valueHeads: hv)))
                        got.append(sliceReplaySSM(starts: gotStarts, steps: gotSteps, keep: keep, valueHeads: hv))
                        if rows > 32 {
                            let si = keep / 32, lk = keep % 32
                            want.append(keep == 0 ? cv : refConvFlat[(keep - 1) ..< keep])
                            got.append(keep == 0 ? cv : (lk > 0 ? convStacks[si][(lk - 1) ..< lk] : convStacks[si - 1][31 ..< 32]))
                        }
                    }
                    guard try Qwen4ExpWideWindows.bitEqual(want, got) else { return false }
                    if rows == 32, i == 0, Qwen4ExpWideWindows.foldWarmEnabled {
                        let warmed = Set(checkedKeeps)
                        for keep in 1 ..< rows where !warmed.contains(keep) {
                            try checkedEval([
                                fold(base: st, tape: gotTape, tapeGB: gotGB, keep: keep, valueHeads: hv),
                            ])
                        }
                    }
                }
                return true
            }) ?? false
            if ok { passed.insert(rows) }
            Qwen4ExpWideWindows.report("gdn deferred wide \(rows)\(rows > 32 ? " (sliced)" : "")", ok ? "bit-exact, used" : "MISMATCH, off")
            if ok, rows == 32 {
                prepareDVSplit(rows: rows, gdn) { qkv, z, a, b, cv, ssm in
                    guard let l = wideLaunch(rows: rows, hk: hk, hv: hv, channels: ch, rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup) else { return nil }
                    let r = l([qkv, z, a, b, cv, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                               qS.reshaped([1]), gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
                    return r.count == 6 ? r : nil
                }
            } else if ok, rows >= 64 {
                prepareDVSplit(rows: rows, gdn) { qkv, z, a, b, cv, ssm in
                    guard let sl = wideStepSliced(gdn, qkv: qkv, z: z, a: a, b: b, convState: cv, ssm: ssm, checking: true) else { return nil }
                    return [sl.normed, concatenated(sl.steps.map(\.convStack), axis: 1), sl.steps.last!.stateFinal,
                            concatenated(sl.steps.map(\.tape), axis: 1), concatenated(sl.steps.map(\.tapeGB), axis: 1), sl.normedSums]
                }
            }
        }
        wideLock.withLock { wideRows = passed }
    }
}
