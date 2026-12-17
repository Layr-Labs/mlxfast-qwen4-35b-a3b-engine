// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpPromptSoftmax {
    /// Check the probabilities themselves, including the distinction between
    /// a masked BF16 minimum and -infinity. Then compare and time the full
    /// four-block chain on the slices and value transpose used by paged QSA.
    static func qualify(_ plan: CBv2Qwen4CausalSoftmax, _ fault: ErrorBox) throws -> Bool {
        let widths = CBv2Qwen4CausalSoftmax.widths
        let floor = MLXArray(bfloat16: Float(bitPattern: 0xff7f_0000))
        try fault.check()
        for n in widths {
            var bits = [UInt16](repeating: 0xff7f, count: 128 * n)
            for i in 0 ..< 128 {
                if i % 4 == 1 { bits[i * n] = 0xff80 }
                if i % 4 == 2 { bits[i * n] = 0x8000 }
                if i % 4 == 3 {
                    // Distinct logits across SIMD groups, including the diagonal.
                    for j in stride(from: 0, to: n, by: 7) {
                        bits[i * n + j] = UInt16(0x3e00 + (j + i) % 512)
                    }
                }
                bits[(i + 1) * n - 1] = i.isMultiple(of: 2) ? 0x7f80 : 0x7fc1
            }
            bits[3 * n] = 0x7f80
            bits[4 * n] = 0x7fc1
            let rows = MLXArray(bits, [128, n]).view(dtype: .bfloat16)
            let qi = MLXArray(((n - 128) ..< n).map(Int32.init), [128, 1])
            let ki = MLXArray((0 ..< n).map(Int32.init), [1, n])
            try fault.check()
            let x = broadcast(rows, to: [1, 2, 8, 128, n])
            let mask = qi .>= ki
            try fault.check()
            let masked = which(mask, x, floor)
            try fault.check()
            let ref = softmax(masked, axis: -1, precise: true)
            try fault.check()
            guard let p = try plan.probe(x, keys: n, fault: fault),
                try Qwen4ExpGDNPrefill.sameBits([p], [ref])
            else { return false }
        }

        var inputs = [[MLXArray]]()
        func run(_ fused: Bool, _ i: Int) throws -> [MLXArray] {
            let x = inputs[i]
            var blocks = [MLXArray]()
            for n in widths {
                let q = x[0][0..., 0..., (n - 128) ..< n, 0...]
                let k = x[1][0..., 0..., 0 ..< n, 0...]
                let v = x[2][0..., 0..., 0 ..< n, 0...]
                try fault.check()
                if fused {
                    guard let block = plan.apply(q, k, v) else { return [] }
                    blocks.append(block)
                } else {
                    blocks.append(
                        MLXFast.scaledDotProductAttention(
                            queries: q, keys: k, values: v, scale: 0.0625, mask: .causal))
                    try fault.check()
                }
            }
            return blocks
        }
        for (i, magnitude) in [Float(1), 6, 0.125].enumerated() {
            let seeds = MLXRandom.split(key: MLXRandom.key(UInt64(0x51A5_0000 + i)), into: 3)
            try fault.check()
            guard seeds.count == 3 else { return false }
            let q = (MLXRandom.normal([1, 16, 512, 256], key: seeds[0]) * magnitude)
                .asType(.bfloat16)
            let k = (MLXRandom.normal([1, 2, 512, 256], key: seeds[1]) * magnitude)
                .asType(.bfloat16)
            let v = MLXRandom.normal([1, 512, 2, 256], key: seeds[2]).asType(.bfloat16)
            try fault.check()
            let values = v.transposed(0, 2, 1, 3)
            try fault.check()
            try checkedEval(q, k, values)
            inputs.append([q, k, values])
            let ref = try run(false, i)
            let blocks = try run(true, i)
            guard blocks.count == widths.count, try Qwen4ExpGDNPrefill.sameBits(blocks, ref)
            else { return false }
        }
        return try Qwen4ExpKernelChoice.preferAlternative(
            "QSA causal block softmax", outputs: widths.count, run: run)
    }
}
