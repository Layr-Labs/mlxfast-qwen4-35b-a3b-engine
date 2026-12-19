// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

/// A paired decode SIMD group consumes one gate row and its up row. Store
/// the two together, including all 32 groups' factors. Each lane reads one
/// uint4 per K step and the SIMD group can fetch all factors in one uint2
/// load per lane. No floating-point conversion during packing or checking.
struct Qwen4ExpGateUpPanel {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    let bank: Packed
    let data: MLXArray

    func matches(_ other: Packed) -> Bool {
        bank.weight === other.weight && bank.scales === other.scales && bank.biases === other.biases
    }

    static func make(_ bank: Packed) throws -> Self? {
        let count = bank.weight.dim(0)
        guard count == 256 || count == 8, bank.bits == 4, bank.groupSize == 64,
            bank.weight.dtype == .uint32, bank.weight.shape == [count, 1024, 256],
            bank.scales.dtype == .bfloat16, bank.scales.shape == [count, 1024, 32],
            bank.biases.dtype == .bfloat16, bank.biases.shape == bank.scales.shape
        else { return nil }
        let inputs = [bank.weight, bank.scales, bank.biases]
        let panel = pack(
            inputs, grid: (32, 512, count), threadGroup: (32, 1, 1),
            outputShapes: [[count, 512, 576]], outputDTypes: [.uint32])
        guard panel.count == 1 else { return nil }
        let flags = check(
            inputs + panel, grid: (32, 1024, count), threadGroup: (32, 1, 1),
            outputShapes: [[count, 1024]], outputDTypes: [.uint32])
        guard flags.count == 1 else { return nil }
        let errors = flags[0].sum()
        try checkedEval(errors)
        guard errors.item(UInt32.self) == 0 else { return nil }
        return Self(bank: bank, data: panel[0])
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_gate_up_panel_pack", inputNames: ["w", "sc", "bi"], outputNames: ["panel"],
        source: """
            const uint3 p = thread_position_in_grid;
            const uint row = p.z * 1024u + p.y;
            device uint* dst = panel + (p.z * 512u + p.y) * 576u;
            const uint g = row * 32u + p.x, u = g + 512u * 32u;
            const ushort4 sb(as_type<ushort>(sc[g]), as_type<ushort>(bi[g]),
                             as_type<ushort>(sc[u]), as_type<ushort>(bi[u]));
            ((device uint2*)dst)[p.x] = as_type<uint2>(sb);
            const device uint2* src = (const device uint2*)w + row * 128u;
            for (uint i = p.x; i < 128u; i += 32u) {
              ((device uint4*)(dst + 64u))[i] = uint4(src[i], src[i + 512u * 128u]);
            }
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    // Walk the original rows, checking every word and both BF16 bit patterns.
    private static let check = MLXFast.metalKernel(
        name: "qwen4_gate_up_panel_check", inputNames: ["w", "sc", "bi", "panel"],
        outputNames: ["bad"],
        source: """
            const uint3 p = thread_position_in_grid;
            const uint row = p.z * 1024u + p.y, side = p.y >> 9;
            const device uint* src = panel + (p.z * 512u + (p.y & 511u)) * 576u;
            const uint g = row * 32u + p.x;
            const ushort2 sb = as_type<ushort2>(src[2u * p.x + side]);
            bool mismatch = sb.x != as_type<ushort>(sc[g]) || sb.y != as_type<ushort>(bi[g]);
            for (uint j = p.x; j < 256u; j += 32u) {
              const uint k = 64u + 4u * (j >> 1) + 2u * side + (j & 1u);
              mismatch |= w[row * 256u + j] != src[k];
            }
            const bool anyBad = simd_any(mismatch);
            if (p.x == 0u) bad[row] = uint(anyBad);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)
}
