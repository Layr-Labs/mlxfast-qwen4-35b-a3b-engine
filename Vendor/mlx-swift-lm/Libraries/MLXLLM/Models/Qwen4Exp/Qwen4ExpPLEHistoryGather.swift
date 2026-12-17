// Copyright © 2026 Eigen Labs.
//
// Fuse the NGramIDKernel's integer hash into the resident grouped gather.
// Reuses the promoted grouped-table buffers; no second copy of model weights.
// The raw-history idea comes from the submitter's PR #71 and private V10, while the grouped
// operand ownership follows ArthurOstapenko's gather in the promoted PR #88.

import Foundation
import MLX

enum Qwen4ExpPLEHistoryGather {
    static let enabled: Bool = {
        let value = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_HISTORY_GATHER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(value ?? "")
    }()

    static let checkedWidths = [1, 2, 3, 4, 8, 16]

    static func kernel(groups: Int) -> MLXFast.MLXFastKernel {
        let names = ["w", "s", "b"].flatMap { kind in (0 ..< groups).map { "\(kind)\($0)" } }
        return MLXFast.metalKernel(
            name: "qwen4_ple_grouped_history_\(groups)",
            inputNames: ["history", "meta", "ws"] + names,
            outputNames: ["out"],
            source: source(groups: groups),
            ensureRowContiguous: true)
    }

    static func source(groups: Int) -> String {
        let select = (0 ..< groups).map { k in
            let condition = k == groups - 1 ? "true" : "row < meta[\(k + 1)]"
            let keyword = k == 0 ? "if" : "else if"
            return
                "    \(keyword) (\(condition)) { w = w\(k); sc = s\(k); bi = b\(k); local = row - meta[\(k)]; }"
        }.joined(separator: "\n")

        return """
            // Each SIMD group owns one (position, n-gram head).
            const uint lane = thread_position_in_grid.x;
            const uint record = thread_position_in_grid.y;
            constexpr int H = (NG - 1) * HPN;
            constexpr int startsCount = \(groups + 1);
            const int h = int(record) % H;
            const int p = NG - 1 + int(record) / H;
            int row32 = 0;
            if (lane == 0) {
                const int n = 2 + h / HPN;
                const int64_t eos = int64_t(EOS);
                uint64_t mixed = uint64_t(history[p]) * uint64_t(meta[startsCount]);
                bool crossed = false;
                for (int k = 1; k < n; ++k) {
                    int64_t token = eos;
                    if (!crossed && p >= k) {
                        token = history[p - k];
                        crossed = token == eos;
                    }
                    mixed ^= uint64_t(token) * uint64_t(meta[startsCount + k]);
                }
                const int64_t size = meta[startsCount + NG + h];
                int64_t r = int64_t(mixed) % size;
                if (r < 0) { r += size; }
                row32 = int(r + meta[startsCount + NG + H + h]);
            }
            const int64_t row = int64_t(simd_shuffle(row32, ushort(0)));
            const device uint32_t* w = w0;
            const device T* sc = s0;
            const device T* bi = b0;
            int64_t local = 0;
            \(select)
            device T* dst = out + size_t(record) * size_t(WORDS) * 8;
            for (uint j = lane; j < WORDS; j += 32) {
                const uint32_t word = w[local * WORDS + int64_t(j)];
                const int e0 = int(j) * 8;
                const int g = e0 / GS;
                const T scale = sc[local * GROUPS + g];
                const T bias = bi[local * GROUPS + g];
                const T weightScale = ws[0];
                #pragma clang fp reassociate(off)
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 8; ++i) {
                    const uint8_t d = uint8_t((word >> (4 * i)) & 0x0fu);
                    const T v = scale * d + bias;
                    dst[e0 + i] = v * weightScale;
                }
            }
            """
    }
}
