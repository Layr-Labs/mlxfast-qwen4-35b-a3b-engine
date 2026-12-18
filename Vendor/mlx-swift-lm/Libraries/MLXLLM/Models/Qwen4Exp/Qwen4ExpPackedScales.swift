// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// A second, smaller copy of the scales and biases of the routed expert banks,
/// made in memory at load. The checkpoint on disk and the dense arrays are not
/// touched; the dense arrays stay for every kernel that does not read the copy.
///
/// Each (scale, bias) pair of bf16 values (32 bits) is held as 20 bits: a
/// `uint16` and a nibble, with the nibbles of eight pairs in one `uint32`.
///
///     p  : [15] fs0  [14] sg  [13:7] bias mantissa  [6:0] scale mantissa
///     n  : [3:1] fd  [0] fs1
///     es = ES_LO + fs          (scale exponent, a window of four values)
///     eb = es + fd + D_LO - 1  (bias exponent, fd 1...7)
///     scale sign = sg, bias sign = !sg
///
/// `fd == 0` marks an escape: the low 17 bits of `p` and `n` index a table of
/// the raw pair (`scale << 16 | bias`), so that no pair is ever approximated.
/// A pair whose signs agree, or whose exponents are outside the windows, is an
/// escape. A bank with more than 8,192 words holding an escape stays dense.
/// Every value is rebuilt by integer operations from the same bf16 bits.
///
/// At load, each bank is packed on the GPU and every pair is rebuilt and
/// compared with the dense array (`bad` count); a bank that fails, or any
/// failed launch, stays dense. Nothing runs unless one of the switches is `1` (judged in 739c4c94: no gain):
///
/// - `DARKBLOOM_QWEN4_PACKED_SCALES` expert front and tail of 2 to 4 rows,
/// - `DARKBLOOM_QWEN4_PACKED_SCALES_JOINT` the paired front (four rows a SIMD group) and
///   tail over two windows,
/// - `DARKBLOOM_QWEN4_PACKED_SCALES_PROMPT` the prompt phase's expert kernel.
///
/// The copy is found by the identity of the bank's `weight` array.
final class Qwen4ExpPackedScalesBank: @unchecked Sendable {
    let source: MLXArray
    let p: MLXArray
    let nibbles: MLXArray
    let table: MLXArray
    /// `[esLo, dLo]` as int32, read by the kernels.
    let params: MLXArray
    let esLo: Int
    let dLo: Int
    /// Words of eight pairs that hold an escape.
    let escapes: Int
    let pairs: Int

    init(
        source: MLXArray, p: MLXArray, nibbles: MLXArray, table: MLXArray, esLo: Int, dLo: Int,
        escapes: Int, pairs: Int
    ) {
        self.source = source
        self.p = p
        self.nibbles = nibbles
        self.table = table
        self.params = MLXArray([Int32(esLo), Int32(dLo)])
        self.esLo = esLo
        self.dLo = dLo
        self.escapes = escapes
        self.pairs = pairs
    }
}

enum Qwen4ExpPackedScales {
    private static func on(_ name: String) -> Bool {
        let raw = Qwen4ExpEnvironment.snapshot[name]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }
    static let decodeEnabled = on("DARKBLOOM_QWEN4_PACKED_SCALES")
    static let jointEnabled = on("DARKBLOOM_QWEN4_PACKED_SCALES_JOINT")
    static let promptEnabled = on("DARKBLOOM_QWEN4_PACKED_SCALES_PROMPT")
    static var anyEnabled: Bool { decodeEnabled || jointEnabled || promptEnabled }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var banks = [ObjectIdentifier: Qwen4ExpPackedScalesBank]()

    /// The checked copy of the bank whose weight array is `weight`; nil when
    /// the bank stays dense (or nothing was packed).
    static func bank(for weight: MLXArray) -> Qwen4ExpPackedScalesBank? {
        guard anyEnabled else { return nil }
        let found = lock.withLock { banks[ObjectIdentifier(weight)] }
        return found?.source === weight ? found : nil
    }

    /// Words (eight pairs) that may hold an escape; the table has 8 entries each.
    static let escapeWordCap = 8192
    static let tableSize = escapeWordCap * 8

    /// Decoder shared by the kernels of every step. Integer work only.
    static let header = """
        inline bool qwen4_sb20_pack(uint s, uint c, int esLo, int dLo, thread uint& p, thread uint& nb) {
          const int es = int((s >> 7) & 255u), ec = int((c >> 7) & 255u);
          const int fs = es - esLo, fd = ec - es - dLo + 1;
          const bool ok = ((s >> 15) != (c >> 15)) && fs >= 0 && fs <= 3 && fd >= 1 && fd <= 7;
          if (!ok) return false;
          p = ((uint(fs) & 1u) << 15) | ((s >> 15) << 14) | ((c & 127u) << 7) | (s & 127u);
          nb = (uint(fd) << 1) | (uint(fs) >> 1);
          return true;
        }

        inline uint2 qwen4_sb20_bits(uint p, uint nib, int esLo, int dLo, const device uint* table) {
          const uint fd = nib >> 1;
          if (fd == 0) {
            const uint idx = (p & 0x3fffu) | (((p >> 15) & 1u) << 14) | ((nib & 1u) << 15);
            const uint t = table[idx];
            return uint2(t >> 16, t & 0xffffu);
          }
          const uint es = uint(esLo) + ((p >> 15) | ((nib & 1u) << 1));
          const uint eb = es + fd + uint(dLo - 1);
          const uint sg = (p >> 14) & 1u;
          return uint2((sg << 15) | (es << 7) | (p & 127u),
              ((sg ^ 1u) << 15) | (eb << 7) | ((p >> 7) & 127u));
        }

        inline float2 qwen4_sb20(uint p, uint nib, int esLo, int dLo, const device uint* table) {
          const uint2 v = qwen4_sb20_bits(p, nib, esLo, dLo, table);
          return float2(as_type<float>(v.x << 16), as_type<float>(v.y << 16));
        }
        """

    /// Routed gate/up pair rows over a packed bank: `pair_rows` with the scale
    /// and bias of each group rebuilt from `pg`/`ng` (and `pu`/`nu`), in the same
    /// order and with the same `qmv_qdot`. `ng` holds a uint32 of nibbles for
    /// every eight pairs; the pointers start at a multiple of eight pairs.
    static let pairHeader = """
        template <typename T, int BITS, int GS, int PPT, int K, int RR>
        inline void pair_rows_sb20(const device T* x_row, const device uint32_t* wg,
            const device uint16_t* pg, const device uint32_t* ng,
            const device uint32_t* wu, const device uint16_t* pu, const device uint32_t* nu,
            int out_row, uint lane, thread float* gate, thread float* up,
            int esLo, int dLo, const device uint32_t* table) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int STEP = GS / VPT;
          constexpr int WB = K * BP / PF, WG = K / GS;
          const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
          const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
          const int gi = out_row * WG + int(lane) / STEP;
          const device T* xp = x_row + int(lane) * VPT;
          for (int k = 0; k < K; k += BLOCK) {
            float xv[VPT];
            const float sum = stock_load_vector<T, VPT, BITS>(xp + k, xv);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RR; ++r) {
              const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
              const uint sh = uint(q & 7) * 4u;
              const float2 sbg = qwen4_sb20(uint(pg[q]), (ng[q >> 3] >> sh) & 15u, esLo, dLo, table);
              const float2 sbu = qwen4_sb20(uint(pu[q]), (nu[q >> 3] >> sh) & 15u, esLo, dLo, table);
              gate[r] += qmv_qdot<VPT, BITS>(g8 + o, xv, sbg.x, sbg.y, sum);
              up[r] += qmv_qdot<VPT, BITS>(u8 + o, xv, sbu.x, sbu.y, sum);
            }
          }
        }
        """

    /// `tail_down<T, 4, 1, R>` (one row of input) over a packed down bank. A row
    /// of the down bank has eight groups, so `nib[row]` is its one word.
    static let tailHeader = """
        template <typename T, int R>
        inline void tail_down_sb20(
            const device T* x, const device uint* w, const device uint16_t* p,
            const device uint32_t* nib, const device uint32_t* table, const device int32_t* prm,
            uint first, uint lane, thread vec<T, R>* out) {
          constexpr int VPT = 16;
          float acc[R] = {};
          uint2 words[R];
          float s[R], b[R];
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            const uint pw = (first + r) * 64 + lane * 2;
            const uint g = (first + r) * 8 + lane / 4;
            words[r] = uint2(*(const device packed_uint2*)(w + pw));
            const float2 sb = qwen4_sb20(
                uint(p[g]), (nib[first + r] >> (4u * (lane / 4u))) & 15u, prm[0], prm[1], table);
            s[r] = sb.x;
            b[r] = sb.y;
          }
          float xv[VPT];
          const float sum = dedup_qmv_load_vector<T, VPT, 4>(x + lane * VPT, xv);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            acc[r] += dedup_qmv_qdot_bytes<VPT, 4>((const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
          }
          #pragma unroll
          for (uint r = 0; r < R; ++r) out[0][r] = T(simd_sum(acc[r]));
        }
        """

    /// `tail_down_lane<T, 4, R>` over a packed down bank (the lane-sum tail).
    static let tailLaneHeader = """
        template <typename T, int R>
        inline T tail_down_lane_sb20(
            const device T* x, const device uint* w, const device uint16_t* p,
            const device uint32_t* nib, const device uint32_t* table, const device int32_t* prm,
            uint first, uint lane) {
          constexpr int VPT = 16;
          float acc[R] = {};
          uint2 words[R];
          float s[R], b[R];
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            const uint pw = (first + r) * 64 + lane * 2;
            const uint g = (first + r) * 8 + lane / 4;
            words[r] = uint2(*(const device packed_uint2*)(w + pw));
            const float2 sb = qwen4_sb20(
                uint(p[g]), (nib[first + r] >> (4u * (lane / 4u))) & 15u, prm[0], prm[1], table);
            s[r] = sb.x;
            b[r] = sb.y;
          }
          float xv[VPT];
          const float sum = dedup_qmv_load_vector<T, VPT, 4>(x + lane * VPT, xv);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            acc[r] += dedup_qmv_qdot_bytes<VPT, 4>((const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
          }
          return T(qwen4_lane_sum<R>(acc, lane));
        }
        """

    private static let flagKernel = MLXFast.metalKernel(
        name: "qwen4_sb20_flag", inputNames: ["s", "c", "prm"], outputNames: ["flags"],
        source: """
            const uint w = thread_position_in_grid.x;
            if (w >= uint(prm[2])) return;
            uint anyEscape = 0;
            for (uint j = 0; j < 8; ++j) {
              uint p = 0, nb = 0;
              if (!qwen4_sb20_pack(s[8 * w + j], c[8 * w + j], prm[0], prm[1], p, nb)) anyEscape = 1;
            }
            flags[w] = anyEscape;
            """,
        header: header, ensureRowContiguous: true)

    private static let packKernel = MLXFast.metalKernel(
        name: "qwen4_sb20_pack", inputNames: ["s", "c", "prm", "escmap"],
        outputNames: ["P", "NIB", "table"],
        source: """
            const uint w = thread_position_in_grid.x;
            if (w >= uint(prm[2])) return;
            const uint pos = escmap[w];
            uint word = 0;
            for (uint j = 0; j < 8; ++j) {
              const uint sv = s[8 * w + j], cv = c[8 * w + j];
              uint p = 0, nb = 0;
              if (!qwen4_sb20_pack(sv, cv, prm[0], prm[1], p, nb)) {
                const uint idx = (pos - 1u) * 8u + j;
                p = (idx & 0x3fffu) | (((idx >> 14) & 1u) << 15);
                nb = (idx >> 15) & 1u;
                table[idx] = (sv << 16) | cv;
              }
              P[8 * w + j] = ushort(p);
              word |= nb << (4u * j);
            }
            NIB[w] = word;
            """,
        header: header, ensureRowContiguous: true)

    private static let verifyKernel = MLXFast.metalKernel(
        name: "qwen4_sb20_verify", inputNames: ["s", "c", "prm", "P", "NIB", "table"],
        outputNames: ["bad_words"],
        source: """
            const uint w = thread_position_in_grid.x;
            if (w >= uint(prm[2])) return;
            uint bad = 0;
            const uint word = NIB[w];
            for (uint j = 0; j < 8; ++j) {
              const uint2 v = qwen4_sb20_bits(
                  uint(P[8 * w + j]), (word >> (4u * j)) & 15u, prm[0], prm[1], table);
              bad += (v.x != uint(s[8 * w + j]) || v.y != uint(c[8 * w + j])) ? 1u : 0u;
            }
            bad_words[w] = bad;
            """,
        header: header, ensureRowContiguous: true)

    /// Packs one bank. Returns nil (dense) on any failure or check.
    static func pack(weight: MLXArray, scales: MLXArray, biases: MLXArray)
        -> Qwen4ExpPackedScalesBank?
    {
        guard scales.dtype == .bfloat16, biases.dtype == .bfloat16, scales.shape == biases.shape,
            let groups = scales.shape.last, groups == 32 || groups == 8, scales.size % 8 == 0
        else { return nil }
        let n = scales.size
        let words = n / 8
        let s = scales.view(dtype: .uint16).reshaped(-1)
        let c = biases.view(dtype: .uint16).reshaped(-1)

        // Windows from every 13th pair. They decide how many escapes there are,
        // never whether a value is exact.
        let sample = [s[.stride(by: 13)], c[.stride(by: 13)]]
        guard (try? checkedEval(sample)) != nil else { return nil }
        let ss = sample[0].asArray(UInt16.self), cs = sample[1].asArray(UInt16.self)
        guard ss.count == cs.count, !ss.isEmpty else { return nil }
        var esCount = [Int](repeating: 0, count: 256)
        var dCount = [Int](repeating: 0, count: 64)
        for i in 0 ..< ss.count {
            let es = Int((ss[i] >> 7) & 255)
            let d = Int((cs[i] >> 7) & 255) - es
            esCount[es] += 1
            if d >= -16, d < 48 { dCount[d + 16] += 1 }
        }
        func best(_ count: [Int], _ width: Int) -> Int {
            var lo = 0
            var top = -1
            var sum = count[0 ..< width].reduce(0, +)
            var start = 0
            while true {
                if sum > top {
                    top = sum
                    lo = start
                }
                if start + width >= count.count { break }
                sum += count[start + width] - count[start]
                start += 1
            }
            return lo
        }
        let esLo = best(esCount, 4)
        let dLo = best(dCount, 7) - 16
        let prm = MLXArray([Int32(esLo), Int32(dLo), Int32(words), 0])
        let grid = (words, 1, 1)
        let group = (256, 1, 1)

        let flagged = flagKernel(
            [s, c, prm], grid: grid, threadGroup: group, outputShapes: [[words]],
            outputDTypes: [.uint32])
        guard flagged.count == 1, (try? checkedEval(flagged)) != nil else { return nil }
        let flags = flagged[0].asArray(UInt32.self)
        guard flags.count == words else { return nil }
        var map = [UInt32](repeating: 0, count: words)
        var escWords = 0
        for w in 0 ..< words where flags[w] != 0 {
            escWords += 1
            if escWords > escapeWordCap { return nil }
            map[w] = UInt32(escWords)
        }

        let packed = packKernel(
            [s, c, prm, MLXArray(map)], grid: grid, threadGroup: group,
            outputShapes: [[n], [words], [tableSize]],
            outputDTypes: [.uint16, .uint32, .uint32], initValue: 0)
        guard packed.count == 3, (try? checkedEval(packed)) != nil else { return nil }

        let checked = verifyKernel(
            [s, c, prm, packed[0], packed[1], packed[2]], grid: grid, threadGroup: group,
            outputShapes: [[words]], outputDTypes: [.uint32])
        guard checked.count == 1 else { return nil }
        let bad = checked[0].sum()
        guard (try? checkedEval(bad)) != nil, bad.item(Int.self) == 0 else { return nil }

        let escapes = escWords
        return Qwen4ExpPackedScalesBank(
            source: weight, p: packed[0], nibbles: packed[1], table: packed[2], esLo: esLo,
            dLo: dLo, escapes: escapes, pairs: n)
    }

    /// Packs the gate/up and the down bank of every layer, when a switch is on.
    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        guard anyEnabled, Device.defaultDevice().deviceType == .gpu else { return }
        lock.withLock { banks.removeAll() }
        let start = DispatchTime.now().uptimeNanoseconds
        var packedBanks = 0
        var denseBanks = 0
        var escapeWords = 0
        var denseBytes = 0
        var packedBytes = 0
        var found = [ObjectIdentifier: Qwen4ExpPackedScalesBank]()
        for layer in layers {
            guard let banks = layer.mlp.switchMLP.qwen4DecodeBanks(
                MLXArray.zeros([4, 8], dtype: .uint32))
            else {
                denseBanks += 2
                continue
            }
            for bank in [banks.gateUp, banks.down] {
                guard bank.bits == 4, bank.groupSize == 64,
                    let result = pack(weight: bank.weight, scales: bank.scales, biases: bank.biases)
                else {
                    denseBanks += 1
                    continue
                }
                found[ObjectIdentifier(bank.weight)] = result
                packedBanks += 1
                escapeWords += result.escapes
                denseBytes += result.pairs * 4
                packedBytes +=
                    result.pairs * 2 + result.pairs / 2 + Self.tableSize * 4
            }
        }
        lock.withLock { banks = found }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-packed-scales] banks packed \(packedBanks) dense \(denseBanks) "
            + "escape-words \(escapeWords) scale+bias MB \(denseBytes >> 20) -> \(packedBytes >> 20) "
            + "load \(Int(ms)) ms decode=\(decodeEnabled) joint=\(jointEnabled) "
            + "prompt=\(promptEnabled)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

/// Switch parsing shared by the verify Q8 launches: `0|false|off|no` off, unset/`1|race` race, anything else forced.
enum Qwen4ExpSB20Interleaved {
    static func envMode(_ key: String) -> (enabled: Bool, force: String?) {
        let r = Qwen4ExpEnvironment.snapshot[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "false", "off", "no"].contains(r) { return (false, nil) }
        if ["", "1", "true", "on", "yes", "race"].contains(r) { return (true, nil) }
        return (true, r)
    }
}
