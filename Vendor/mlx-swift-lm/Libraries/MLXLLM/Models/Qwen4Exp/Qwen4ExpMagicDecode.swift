// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact nibble-to-float decode for the 4-bit routed expert rows (from
// akki-rock05 c2319f01).
//
// The 4-bit qdot multiplies an activation by `(word & mask)`, an integer below
// 2^16, converted to float. For 0 <= v < 2^23 the float with bits
// `0x4B000000 | v` is exactly 2^23 + v, so subtracting 2^23 gives exactly
// `float(v)` (+0 for v = 0). Every product, sum and rounding after it is the
// original expression's.
//
// Used by the lanes front (`qmv_qdot`, also through the one-group `pair_rows`)
// and by the packed tail (`tail_qdot4`, which takes its four 16-bit words from
// the loaded `uint2`). Both kernels are compared bit for bit with their
// previous forms at load by their own checks. Kill:
// `DARKBLOOM_QWEN4_MAGIC_DECODE=0` (the headers then compile as before).

import Foundation
import MLXLMCommon

enum Qwen4ExpMagicDecode {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MAGIC_DECODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let on = !["0", "false", "off", "no"].contains(raw ?? "")
        FileHandle.standardError.write(Data("[qwen4-magic] decode \(on ? "on" : "off")\n".utf8))
        return on
    }()

    // Each masked value is a four-bit integer times a power of two, at most 61440.
    // The half conversion is exact. Keep all products and additions in float.
    static let wide = enabled ? """
        using namespace metal;
        #define QWEN4_WIDE_Q4 1
        inline float qwen4_wide_qdot4(uint2 packed, const thread float* xt,
                                       float scale, float bias, float sum) {
          const ushort4 ws = as_type<ushort4>(packed);
          const float4 a = float4(half4(ws & ushort(0x000f)));
          const float4 b = float4(half4(ws & ushort(0x00f0)));
          const float4 c = float4(half4(ws & ushort(0x0f00)));
          const float4 d = float4(half4(ws & ushort(0xf000)));
          float accum = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 4; ++i) {
            accum += (xt[4*i] * a[i] + xt[4*i+1] * b[i] + xt[4*i+2] * c[i] + xt[4*i+3] * d[i]);
          }
          return scale * accum + sum * bias;
        }

        """ : ""

    /// Prepended to a kernel header; the switch is the macro it defines.
    static let define = """
        using namespace metal;
        #define QWEN4_MAGIC_DECODE \(enabled ? 1 : 0)
        inline float qwen4_magic_u(uint v) { return as_type<float>(0x4B000000u | v) - 8388608.0f; }

        """
}
