// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Exact nibble-to-float decode for the 4-bit routed expert rows.
//
// The 4-bit qdot multiplies an activation by `(word & mask)`, an integer below
// 2^16, converted to float. The GPU's int-to-float convert is a slower
// instruction than an add. For 0 <= v < 2^23 the float with bits `0x4B000000 | v`
// is exactly 2^23 + v, so subtracting 2^23 gives exactly `float(v)`, with the
// same sign (+0 for v = 0). Every product, sum and rounding after it is the
// original expression's. The disassembly of the compiled kernels shows the
// convert replaced one for one by a float add.
//
// Used by the lanes front (`qmv_qdot`) and by the packed tail (`tail_qdot4`,
// which also takes its four 16-bit words from the loaded `uint2` instead of
// rebuilding them from bytes). Both kernels are compared bit for bit with their
// previous forms at load by their own checks. Kill:
// `DARKBLOOM_QWEN4_MAGIC_DECODE=0` (the headers then compile as before).

import Foundation
import MLXLMCommon

enum Qwen4ExpMagicDecode {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MAGIC_DECODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Prepended to a kernel header; the switch is the macro it defines.
    static let define = """
        using namespace metal;
        #define QWEN4_MAGIC_DECODE \(enabled ? 1 : 0)
        inline float qwen4_magic_u(uint v) { return as_type<float>(0x4B000000u | v) - 8388608.0f; }

        """
}
