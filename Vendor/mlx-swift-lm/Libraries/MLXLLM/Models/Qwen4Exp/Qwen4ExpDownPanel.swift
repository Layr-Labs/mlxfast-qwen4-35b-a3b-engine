// Copyright © 2026 Eigen Labs.

import MLX
import MLXLMCommon

/// One 4-output by 512-input tile per SIMD group. The first 128 bytes
/// hold all factors in group-major order. Two 512-byte stripes then
/// hold the lane's eight words for rows (0,1) and (2,3) respectively.
/// Only integer permutations, with a separate inverse check on every row.
struct Qwen4ExpDownPanel {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    let bank: Packed
    let data: MLXArray

    func matches(_ other: Packed) -> Bool {
        bank.weight === other.weight && bank.scales === other.scales && bank.biases === other.biases
    }

    static func make(_ bank: Packed) throws -> Self? {
        guard bank.bits == 4, bank.groupSize == 64, bank.weight.dtype == .uint32,
            bank.weight.shape == [256, 2048, 64], bank.scales.dtype == .bfloat16,
            bank.scales.shape == [256, 2048, 8], bank.biases.dtype == .bfloat16,
            bank.biases.shape == bank.scales.shape
        else { return nil }
        let inputs = [bank.weight, bank.scales, bank.biases]
        let panel = pack(
            inputs, grid: (32, 512, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, 512, 288]], outputDTypes: [.uint32])
        guard panel.count == 1 else { return nil }
        let flags = check(
            inputs + panel, grid: (32, 2048, 256), threadGroup: (32, 1, 1),
            outputShapes: [[256, 2048]], outputDTypes: [.uint32])
        guard flags.count == 1 else { return nil }
        let errors = flags[0].sum()
        try checkedEval(errors)
        guard errors.item(UInt32.self) == 0 else { return nil }
        return Self(bank: bank, data: panel[0])
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_down_quad_pack", inputNames: ["w", "sc", "bi"], outputNames: ["panel"],
        source: """
            const uint3 p = thread_position_in_grid;
            const uint tile = p.z * 512u + p.y;
            device uint* dst = panel + tile * 288u;
            const uint g = tile * 32u + (p.x & 3u) * 8u + (p.x >> 2);
            dst[p.x] = as_type<uint>(ushort2(as_type<ushort>(sc[g]), as_type<ushort>(bi[g])));
            const device uint2* src = (const device uint2*)w + tile * 128u + p.x;
            device uint4* codes = (device uint4*)(dst + 32u);
            codes[p.x] = uint4(src[0], src[32]);
            codes[p.x + 32u] = uint4(src[64], src[96]);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)

    private static let check = MLXFast.metalKernel(
        name: "qwen4_down_quad_check", inputNames: ["w", "sc", "bi", "panel"],
        outputNames: ["bad"],
        source: """
            const uint3 p = thread_position_in_grid;
            const uint row = p.z * 2048u + p.y, r = row % 4u;
            const device uint* src = panel + (row / 4u) * 288u;
            const uint g = row * 8u + (p.x % 8u);
            const ushort2 sb = as_type<ushort2>(src[4u * (p.x % 8u) + r]);
            bool mismatch = sb.x != as_type<ushort>(sc[g]) || sb.y != as_type<ushort>(bi[g]);
            for (uint j = p.x; j < 64u; j += 32u) {
              const uint off = 32u + 128u * (r / 2u) + 4u * (j / 2u) + 2u * (r % 2u) + j % 2u;
              mismatch |= w[row * 64u + j] != src[off];
            }
            const bool anyBad = simd_any(mismatch);
            if (p.x == 0u) bad[row] = uint(anyBad);
            """, header: "using namespace metal;\n", ensureRowContiguous: true)
}
