// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// AHEAD: REG_FAST's tiles and tensor ops (`Qwen4ExpPrefillMoERegFast`) with
/// persistent cooperative-tensor accumulators across the K loop, early weight
/// prefetch (`kAhead` 64-deep steps), early activation loads (`e`), and
/// compile-time constant `N` and `K` (`c`). Each output element keeps
/// REG_FAST's exact MMA chain and K order, so the bits are identical.
///
/// `DARKBLOOM_QWEN4_PFMOE_AHEAD`: `0` is off; otherwise the forms to try for
/// each projection (default `up=3ec;down=1ec`). At load every form is compared
/// bit for bit with REG_FAST on all check routes and raced against it. A
/// difference, error, or lost race keeps REG_FAST.
enum Qwen4ExpPrefillMoEAhead {
    struct Form: Hashable, Sendable {
        /// 0: REG_FAST's own K loop.
        let steps: Int
        let early: Bool
        /// N and K are constants of the projection, not read from `params`.
        let fixed: Bool
        var name: String { "\(steps)\(early ? "e" : "")\(fixed ? "c" : "")" }
    }

    /// What a launch runs: the form chosen at load, REG_FAST, or one form.
    enum Pick {
        case served
        case off
        case form(Form)
    }

    struct Probe {
        let name: String
        let tokens: Int
        let sorted: Qwen4ExpPrefillMoE.Sorted
        let gateUp: MLXArray
        let down: MLXArray
    }

    private static let standard = "up=1ec,2ec,3ec;down=1ec,2ec"

    private static let forms: (up: [Form], down: [Form]) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PFMOE_AHEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let spec = raw.flatMap { $0.isEmpty ? nil : $0 } ?? standard
        var out: (up: [Form], down: [Form]) = ([], [])
        if ["0", "off", "false", "no"].contains(spec) { return out }
        for part in spec.split(separator: ";") {
            let sides = part.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard sides.count == 2 else { continue }
            let list = sides[1].split(separator: ",").compactMap { item -> Form? in
                var item = item
                let fixed = item.hasSuffix("c")
                if fixed { item = item.dropLast() }
                let early = item.hasSuffix("e")
                if early { item = item.dropLast() }
                guard let steps = Int(item), (0 ... 3).contains(steps), steps > 0 || (fixed && !early)
                else { return nil }
                return Form(steps: steps, early: early, fixed: fixed)
            }
            if sides[0] == "up" { out.up = list } else if sides[0] == "down" { out.down = list }
        }
        return out
    }()

    private static let lock = NSLock()
    private struct Key: Hashable {
        let form: Form
        let up: Bool
    }
    nonisolated(unsafe) private static var built: [Key: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var unavailable: Set<Key> = []
    nonisolated(unsafe) private static var servedFixed: (up: Bool, down: Bool) = (false, false)
    nonisolated(unsafe) private static var served:
        (up: MLXFast.MLXFastKernel?, down: MLXFast.MLXFastKernel?) = (nil, nil)

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data("[qwen4-pfmoe-ahead] \(message)\n".utf8))
    }

    /// The bank shape a projection's fixed kernels are compiled for.
    private static func dims(_ swiGLU: Bool) -> (n: Int, k: Int) {
        swiGLU ? (1024, 2048) : (2048, 512)
    }

    /// The kernel a launch of an `n` by `k` bank takes, or nil: REG_FAST's.
    static func kernel(swiGLU: Bool, n: Int, k: Int, _ pick: Pick) -> MLXFast.MLXFastKernel? {
        let fits = dims(swiGLU) == (n, k)
        switch pick {
        case .off: return nil
        case .form(let form): return form.fixed && !fits ? nil : kernel(form, swiGLU)
        case .served:
            return lock.withLock {
                (swiGLU ? servedFixed.up : servedFixed.down) && !fits
                    ? nil : swiGLU ? served.up : served.down
            }
        }
    }

    static func reset() {
        lock.withLock {
            served = (nil, nil)
            servedFixed = (false, false)
        }
    }

    private static func kernel(_ form: Form, _ swiGLU: Bool) -> MLXFast.MLXFastKernel? {
        // A form without fixed sizes is one kernel for both projections.
        let key = Key(form: form, up: swiGLU || !form.fixed)
        return lock.withLock {
            if let found = built[key] { return found }
            if unavailable.contains(key) { return nil }
            guard let made = make(form, swiGLU) else {
                unavailable.insert(key)
                return nil
            }
            built[key] = made
            return made
        }
    }

    // The register kernel's text with its K loop replaced by `ahead_loop`.
    private static func make(_ form: Form, _ swiGLU: Bool) -> MLXFast.MLXFastKernel? {
        var source = Qwen4ExpPrefillMoENax.source
        var suffix = ""
        if form.fixed {
            let (n, k) = dims(swiGLU)
            for (old, new) in [
                ("const int N = params[0];", "constexpr int N = \(n);"),
                ("const int K = params[1];", "constexpr int K = \(k);"),
            ] {
                guard source.components(separatedBy: old).count == 2 else {
                    log("kernel body changed, pattern not found once: off")
                    return nil
                }
                source = source.replacingOccurrences(of: old, with: new)
            }
            suffix = "_n\(n)k\(k)"
        }
        if form.steps == 0 {
            return Qwen4ExpPrefillMoERegFast.makeKernel(
                earlyX: !swiGLU, fixed: (source, suffix))
        }
        var header = Qwen4ExpPrefillMoENax.tileHeader(
            "qwen4_gqmm", bm: 32, bn: 64, bk: 64, wm: 1, registers: true)
        let tile =
            "template <typename T, bool DB, bool ROW_MAP, bool EPI>\nMETAL_FUNC void gather_tile("
        let loop = aheadLoop.replacingOccurrences(of: "AHEAD_STEPS", with: "\(form.steps)")
            .replacingOccurrences(of: "EARLY_X", with: form.early ? "true" : "false")
        let edits = [
            (tile, loop + tile),
            (
                "  for (int kb = 0; kb < K_it; kb++) {\n    k_step(Ws, kb);\n  }\n",
                """
                  if (m_frags <= 1) {
                    ahead_loop<T, 1>(loader, x, x_off, K_it, lane, D);
                  } else {
                    ahead_loop<T, kTM>(loader, x, x_off, K_it, lane, D);
                  }

                """
            ),
        ]
        for (old, new) in edits {
            guard header.components(separatedBy: old).count == 2 else {
                log("kernel text changed, pattern not found once: off")
                return nil
            }
            header = header.replacingOccurrences(of: old, with: new)
        }
        if Qwen4ExpMagicDecodeExt.promptExpert {
            let old = "scale[r] * float((uint(packs[r]) >> (4 * j)) & 0xfu) + bias[r]"
            if header.components(separatedBy: old).count == 2 {
                header =
                    Qwen4ExpMagicDecodeExt.function
                    + header.replacingOccurrences(
                        of: old,
                        with: "scale[r] * qwen4_magic_u((uint(packs[r]) >> (4 * j)) & 0xfu) + bias[r]")
            }
        }
        return Qwen4ExpPrefillMoENax.build(
            name: "qwen4_pfmoe_nax_affine4_bm32_bk64_reg_ahead\(form.steps)\(form.early ? "e" : "")"
                + suffix,
            source: source, header: header)
    }

    /// After REG_FAST's own check passed: each form on the same routes and banks,
    /// every bit first, then a race. Errors stay in this scope.
    static func prepare(_ probes: [Probe], run: (Probe, Bool, Pick) -> MLXArray) {
        reset()
        guard !forms.up.isEmpty || !forms.down.isEmpty else {
            log("off")
            return
        }
        let timed = probes.filter { $0.tokens == 512 }
        for gateUp in [true, false] {
            let side = gateUp ? "up" : "down"
            var best: Form?
            for form in gateUp ? forms.up : forms.down {
                guard kernel(form, gateUp) != nil else { continue }
                let incumbent = best
                let base: Pick = incumbent.map { Pick.form($0) } ?? .off
                let verdict: String? = try? withError { fault -> String in
                    for probe in probes {
                        let want = run(probe, gateUp, .off)
                        let got = run(probe, gateUp, .form(form))
                        try fault.check()
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        try checkedEval(want, got)
                        guard Qwen4ExpPrefillMoE.sameBits(want, got) else {
                            return "\(probe.name) DIFFERENT"
                        }
                    }
                    guard !timed.isEmpty else { return "bit-exact, no timed probe" }
                    let won = try Qwen4ExpKernelChoice.preferAlternative(
                        "pfmoe ahead \(side) \(form.name) vs \(incumbent?.name ?? "reg-fast") rows=4096",
                        outputs: 1, trials: 24, cutoff: 0.99
                    ) { alternative, i in
                        let y = run(
                            timed[i % timed.count], gateUp, alternative ? .form(form) : base)
                        try fault.check()
                        return [y]
                    }
                    try fault.check()
                    if won { best = form }
                    return "bit-exact, " + (won ? "selected" : "kept \(incumbent?.name ?? "reg-fast")")
                }
                log("\(side) \(form.name): \(verdict ?? "failed")")
            }
            let chosen = best.flatMap { kernel($0, gateUp) }
            let fixed = best?.fixed ?? false
            lock.withLock {
                if gateUp {
                    served.up = chosen
                    servedFixed.up = fixed
                } else {
                    served.down = chosen
                    servedFixed.down = fixed
                }
            }
            log("\(side) serves \(best.map { "ahead \($0.name)" } ?? "reg-fast")")
        }
    }

    private static let aheadLoop = """
        // One tile's K loop with the accumulators kept in their cooperative
        // tensors and the weights fetched kAhead 64-deep steps early. The ops,
        // operands and K order are k_step's.
        STEEL_CONST short kAhead = AHEAD_STEPS;
        STEEL_CONST bool kEarlyX = EARLY_X;
        struct AheadStep { uint4 w0, w1; float s, b; };

        template <typename T, short kF, typename L>
        METAL_FUNC void ahead_loop(
            const thread L& ld, const device T* x, const thread uint (&x_off)[kTM][2],
            const int K_it, const uint lane, thread NAXTile<float, kTM, kTN>& D) {
          constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
              16, 32, 16, false, true, true,
              mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
          mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
          auto ca = op.template get_left_input_cooperative_tensor<T, T, float>();
          auto cb = op.template get_right_input_cooperative_tensor<T, T, float>();
          using CA = metal::remove_addrspace_t<decltype(ca)>;
          using CB = metal::remove_addrspace_t<decltype(cb)>;
          auto c0 = op.template get_destination_cooperative_tensor<CA, CB, float>();
          auto c1 = op.template get_destination_cooperative_tensor<CA, CB, float>();
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 16; i++) { c0[i] = 0; c1[i] = 0; }

          auto fetch = [&](const int kb, thread AheadStep& st) {
            // Packed: a bank may be a mapped view with only 4-byte alignment.
            const device packed_uint4* p = (const device packed_uint4*)(ld.src + kb * 8);
            st.w0 = uint4(p[0]);
            st.w1 = uint4(p[1]);
            st.s = float(ld.scales[kb]);
            st.b = float(ld.biases[kb]);
          };
          AheadStep st[kAhead];
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kAhead; i++) {
            if (i < K_it) fetch(i, st[i]);
          }

          for (int kb = 0; kb < K_it; kb++) {
            const AheadStep now = st[0];
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i + 1 < kAhead; i++) st[i] = st[i + 1];
            if (kb + kAhead < K_it) fetch(kb + kAhead, st[kAhead - 1]);
            vec<T, 4> ax[4][kF][2];
            if (kEarlyX) {
              STEEL_PRAGMA_UNROLL
              for (short q = 0; q < 4; q++) {
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < kF; i++) {
                  STEEL_PRAGMA_UNROLL
                  for (short h = 0; h < 2; h++) {
                    ax[q][i][h] =
                        *(const device vec<T, 4>*)(x + x_off[i][h] + kb * 64 + q * 16);
                  }
                }
              }
            }
            float4 scale, bias;
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 4; r++) {
              const ushort src = ushort((lane & ~9u) | uint((r & 1) + (r >> 1) * 8));
              scale[r] = simd_shuffle(now.s, src);
              bias[r] = simd_shuffle(now.b, src);
            }
            STEEL_PRAGMA_UNROLL
            for (short q = 0; q < 4; q++) {
              const uint2 raw =
                  q == 0 ? now.w0.xy : q == 1 ? now.w0.zw : q == 2 ? now.w1.xy : now.w1.zw;
              const ushort4 packs = transpose_packs(raw, lane);
              STEEL_PRAGMA_UNROLL
              for (short r = 0; r < 4; r++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; j++) {
                  cb[r * 4 + j] = static_cast<T>(
                      scale[r] * float((uint(packs[r]) >> (4 * j)) & 0xfu) + bias[r]);
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short i = 0; i < kF; i++) {
                STEEL_PRAGMA_UNROLL
                for (short h = 0; h < 2; h++) {
                  vec<T, 4> v;
                  if (kEarlyX) {
                    v = ax[q][i][h];
                  } else {
                    v = *(const device vec<T, 4>*)(x + x_off[i][h] + kb * 64 + q * 16);
                  }
                  STEEL_PRAGMA_UNROLL
                  for (short c = 0; c < 4; c++) ca[h * 4 + c] = v[c];
                }
                if (i == 0) op.run(ca, cb, c0); else op.run(ca, cb, c1);
              }
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short e = 0; e < 8; e++) {
            D.frag_at(0, 0)[e] = c0[e];
            D.frag_at(0, 1)[e] = c0[8 + e];
            if (kF > 1) {
              D.frag_at(1, 0)[e] = c1[e];
              D.frag_at(1, 1)[e] = c1[8 + e];
            }
          }
        }


        """
}
