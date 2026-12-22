// Copyright © 2026 Eigen Labs.
//
// The shared expert's gate and up projections (2048 -> 512 each, 8-bit, groups of 128) of a wide window on the GPU's matrix units, with the
// engine's bits, their activation and the gate logit in the same launch. The method is that of `Qwen4ExpSettledQ8`: a tile forms its outputs
// and a bound on the difference to the engine's order, and forms again, in that order, every output whose bf16 the bound does not settle.
// A tile of 16 outputs is eight gates and the same eight ups, so it holds both factors of its activations.
// Two launches, as before: the rows' pass takes the place of the present packing, the tiles that of the present product.
//
// The bound counts half a spacing for each loss of a sum on the units, so nothing here serves where they do not round to nearest (`nearest`).
//
// `DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP` (default `1`): `0` off, `1` on if it wins the race at load, `force` on without the race. `_104=0`, `_128=0`
// after the name: not at that width. Load log: `[qwen4-settled-gate-up]`.
// `DARKBLOOM_QWEN4_SETTLED_SHARED_LAST` (default `1`): `0`, the product starts in front of the routed experts' one launch, as before. `_104=0`, `_128=0`
// after the name: at that width.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledGateUp {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank
    /// By the gate's weight, scales and biases: codes, scales and biases, column factors.
    typealias Table = [Bank.Key: [MLXArray]]

    static let k = 2048, n = 1024
    static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP"] ?? "1").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = ["1", "on", "true", "yes", "force"].contains(mode)
    static let widths = [104, 128].filter { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP_\($0)") }
    /// At 24 rows, where the routed experts stay on their present launch (`Qwen4ExpPairExperts.runSettledFront`): the rows of a tile, 24 or 16
    /// (then the second tile is half empty). That it pays there is from `ed83fcf2` (ercumentyildirim), whose product is another one.
    /// `DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP_24=24`, `16`, `0`: the launch before it. Default `24`.
    static let few: [Int: Int] = {
        let rows = Int((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_GATE_UP_24"] ?? "24").trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        return enabled && [16, 24].contains(rows) ? [24: rows] : [:]
    }()
    /// The units round to nearest, in this product's shape too.
    static let nearest = Qwen4ExpAccelQ8.nearest32 && Qwen4ExpAccelQ8.checkNearest(16, 16, 32)
    static let nearest24 = nearest && Qwen4ExpAccelQ8.checkNearest(24, 16, 32)

    /// `DARKBLOOM_QWEN4_SETTLED_EXACT_STEPS=1`: at 104 and 128 rows too the bound leaves out the engine's product of the octet sum and b where it is
    /// exact, from `ed83fcf2` (ercumentyildirim); `all`: and counts the steps of an octet by spacings. `0`: neither. Default `all`. Tiles of 24 rows have the first.
    private static let exactSteps: Int = {
        switch (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_EXACT_STEPS"] ?? "all").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "on", "true", "yes": 2
        case "all": 3
        default: 0
        }
    }()

    /// Widths at which the product starts behind the one launch of the routed experts (the replay front's), both behind the same barrier.
    /// That launch reads nearly all the time and the product is nearly all arithmetic, so it takes less as the second of the two.
    static let last = !Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_LAST") ? []
        : [104, 128].filter { Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARED_LAST_\($0)") }

    struct Plan {
        let w: Int
        /// The order of the launches alone; the values are the same.
        var last: Bool { Qwen4ExpSettledGateUp.last.contains(w) }
        fileprivate let rows: Launch, product: Launch
        fileprivate let tables: Table

        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> [MLXArray]? { Bank.key(w, s, b).flatMap { tables[$0] } }

        /// Activations [1, w, 512] and gate logits [1, w, 1]. `x`: what the rows' pass reads. `a`: the front's inputs, `x` first.
        /// `bound`: the layer's tables, looked up before a trace.
        func apply(_ x: MLXArray, _ a: [MLXArray], bound: [MLXArray]? = nil) -> [MLXArray]? {
            guard let r = prep(x) else { return nil }
            return apply(ready: r, a, bound: bound)
        }

        /// The same with another launch beside the product. `behind` gets the rows' pass and starts it; the product starts behind what it returns.
        func apply(_ x: MLXArray, _ a: [MLXArray], bound: [MLXArray]?, behind: (MLXArray) -> MLXArray?) -> [MLXArray]? {
            guard a.count >= 10, let t = bound ?? table(a[1], a[2], a[3]), t.count == 3, var r = prep(x), let other = behind(r[0]) else { return nil }
            r[0] = depends(input: r[0], dependencies: [other])
            return apply(ready: r, a, bound: t)
        }

        /// The rows' pass alone.
        func prep(_ x: MLXArray) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.size == w * k else { return nil }
            let r = rows([x])
            return r.count == 5 ? r : nil
        }

        /// `ready`: what `prep` made of `x`.
        func apply(ready r: [MLXArray], _ a: [MLXArray], bound: [MLXArray]? = nil) -> [MLXArray]? {
            guard r.count == 5, a.count >= 10, let t = bound ?? table(a[1], a[2], a[3]), t.count == 3 else { return nil }
            Qwen4ExpServedLog.note(.q8, "settled, shared expert's gate and up", (k, n, w))
            let y = product([r[0], r[1], r[2]] + t + [r[3], r[4], a[0], a[7], a[8], a[9]])
            return y.count == 2 ? y : nil
        }
    }

    /// `tile`: its rows.
    static func makePlan(w: Int, tables: Table, tile: Int = 16) -> Plan? {
        let steps = max(exactSteps, few[w] == tile ? 2 : 0)
        guard w % 8 == 0, tile == 16 || tile == 24, let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
        let across = (w + tile - 1) / tile, padded = across * tile, packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: k, outputDim: 1, bits: 8)
        return Plan(
            w: w,
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_gate_up_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp", "wild"], source: rowsSource,
                header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w), ("R", tile), ("STEPS", steps)], grid: (k / 8, padded, 1), threadGroup: (k / 8, 1, 1),
                outputShapes: [[padded * k], [padded * 32], [padded * 128], [padded * 256], [padded * 8]],
                outputDTypes: [.bfloat16, .float32, .bfloat16, .float32, .uint8]),
            product: MLXFast.metalKernel(
                name: "qwen4_settled_gate_up_whole",
                inputNames: ["xp0", "gx0", "lim0", "cs", "co", "caps", "sp0", "wild0", "x", "w_l", "s_l", "b_l"], outputNames: ["act", "yl"],
                source: productSource,
                header: base + "\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    + "using namespace metal;\nusing namespace mpp::tensor_ops;\n",
                ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("N", n), ("W", tile), ("ROWS", w), ("PACKS", packs)],
                grid: (128 * across, n / 16 + (w + 4 * across - 1) / (4 * across), 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, w, 512], [1, w, 1]], outputDTypes: [.bfloat16, .bfloat16]),
            tables: tables)
    }

    // MARK: Tables and checks, at load

    /// Codes less 128 in blocks, scale and bias of each group of 64, 64 column factors an output: 2.375 MiB a layer.
    static let tableBytes = n * k + n * 64 * 2 + n * 128 * 2

    /// Weight, scales and biases of one projection, if the shape is right and every scale and bias is 0 or in the range the bound needs.
    static func checked(_ linear: Linear, k: Int, n: Int) -> [MLXArray]? {
        guard let q = linear as? QuantizedLinear, ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bits == 8, q.groupSize == 128, q.mode == .affine, q.bias == nil, q.weight.shape == [n, k / 4], q.weight.dtype == .uint32,
            q.scales.shape == [n, k / 128], q.scales.dtype == .bfloat16, let b = q.biases, b.shape == q.scales.shape, b.dtype == .bfloat16
        else { return nil }
        let inside = [q.scales, b].map { v -> MLXArray in
            let size: MLXArray = abs(v.asType(.float32))
            return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
        }
        guard (try? checkedEval(inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
        return [q.weight, q.scales, b]
    }

    /// Weights, scales and biases of every layer's gate and up; nil if one has another shape or range.
    static func layers(_ blocks: [Qwen35SparseMoeBlock]) -> [[MLXArray]]? {
        let all = blocks.compactMap { b -> [MLXArray]? in
            guard let gate = checked(b.sharedExpert.gateProj, k: k, n: n / 2), let up = checked(b.sharedExpert.upProj, k: k, n: n / 2) else { return nil }
            return gate + up
        }
        return all.count == blocks.count ? all : nil
    }

    /// Tables of all layers, one set for all widths; nil without room. `layers`: gate's, then up's weight, scales and biases.
    static func pack(_ layers: [[MLXArray]]) throws -> Table? {
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (layers.count + 4) * tableBytes <= cap / 10 * 8 else { return nil }
        let launch = MLXFast.metalKernel(
            name: "qwen4_settled_gate_up_tables", inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"], source: tableSource,
            header: "using namespace metal;\n#define COLUMN(o) ((((o) >> 4u) << 3u) + ((o) & 7u) + (((o) & 8u) << 6u))\n", ensureRowContiguous: true
        ).prepare(
            template: [("K", k)], grid: (32, n, 1), threadGroup: (32, 1, 1),
            outputShapes: [[n * k], [n * 64], [n * 128]], outputDTypes: [.int8, .bfloat16, .bfloat16])
        var out = Table()
        for a in layers {
            // Each group of 128 twice: the kernels count in groups of 64.
            let t = launch([
                concatenated([a[0], a[3]], axis: 0), repeated(concatenated([a[1], a[4]], axis: 0), count: 2, axis: 1),
                repeated(concatenated([a[2], a[5]], axis: 0), count: 2, axis: 1),
            ])
            guard t.count == 3, let key = Bank.key(a[0], a[1], a[2]) else { return nil }
            try checkedEval(t)
            out[key] = t
        }
        return out
    }

    /// The plan of one width if every layer gives the bits of the present pair on every kind of input; nil otherwise.
    /// `fronts`: each layer's front inputs without `x`: gate, up and gate logit, weight, scales and biases of each.
    static func plan(w: Int, fronts: [[MLXArray]], tables: Table, tile: Int = 16, present: ([MLXArray]) -> [MLXArray]?) throws -> Plan? {
        guard let plan = makePlan(w: w, tables: tables, tile: tile) else { return nil }
        let kinds = probes(w: w, k: k)
        try checkedEval(kinds)
        for bank in fronts {
            for x in kinds {
                let a = [x] + bank
                guard let now = present(a), let next = plan.apply(x, a), now.count == 2 else { return nil }
                let equal = zip(now, next).map { same($0, $1) }
                try checkedEval(equal)
                guard equal.allSatisfy({ $0.item(Bool.self) }) else { return nil }
            }
        }
        return plan
    }

    /// Whether two bf16 arrays have the same bits, or NaN in the same places.
    static func same(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let u = a.reshaped([-1]), v = b.reshaped([-1])
        guard u.size == v.size, u.dtype == .bfloat16, v.dtype == .bfloat16 else { return MLXArray(false) }
        return ((u.view(dtype: .uint16) .== v.view(dtype: .uint16)) .|| (isNaN(u) .&& isNaN(v))).all()
    }

    /// Plain values, sizes spread over 2^24, sums that cancel, zeros of both signs with empty groups, level rows, and the ends of the range
    /// with infinities and NaN in some rows.
    static func probes(w: Int, k: Int) -> [MLXArray] {
        func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5353_8000 + w * 16 + i))) }
        func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5353_C000 + w * 16 + i))) }
        let spread: MLXArray = exp(pick(0, [1, w, k]) * Float(16.6) - Float(11))
        let half: MLXArray = normal(2).reshaped([1, w, k / 2, 2])[0..., 0..., 0..., 0 ..< 1]
        let nudge: MLXArray = which(pick(1, [1, w, k / 2, 1]) .< Float(0.1), Float(-1.0078125), Float(-1))
        let cancel: MLXArray = concatenated([half, half * nudge], axis: 3).reshaped([1, w, k])
        let empty: MLXArray = repeated(which(pick(2, [1, w, k / 64]) .< Float(0.3), Float(0), Float(1)), count: 64, axis: 2)
        let zeros: MLXArray = which(pick(3, [1, w, k]) .< Float(0.5), Float(0), normal(3)) * empty * which(pick(4, [1, w, k]) .< Float(0.5), Float(-1), Float(1))
        let level: MLXArray = broadcast(normal(5)[0..., 0..., 0 ..< 1], to: [1, w, k])
        var ends = (normal(4) * Float(0.25)).asType(.bfloat16)
        let chosen: MLXArray = pick(6, [1, w, k]) + which(pick(7, [1, w, 1]) .< Float(0.5), Float(1), Float(0))
        for (i, bits) in ([0x0001, 0x0080, 0x8D00, 0x5D80, 0xFB00, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0] as [UInt16]).enumerated() {
            let row: MLXArray = (MLXArray(0 ..< Int32(w)).reshaped([1, w, 1]) % 8) .== Int32(i % 8)
            let here: MLXArray = (chosen .>= Float(i) * Float(4e-3)) .&& (chosen .< Float(i + 1) * Float(4e-3))
            ends = which(i < 5 ? here : here .&& row, MLXArray([bits]).view(dtype: .bfloat16), ends)
        }
        return [normal(0) * Float(0.25), normal(1) * spread, cancel, zeros, level, ends].map { contiguous($0.asType(.bfloat16)) }
    }

    static func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-gate-up] \(text)\n".utf8)) }

    // MARK: Metal

    static let tableSource = #"""
const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u;
constexpr uint G = uint(K / 64), LS = G;
const uint block = (n >> 5u) * G + g, from = COLUMN(n);
const device uchar* c = (const device uchar*)w + from * uint(K) + g * 64u;
const bfloat s16 = sc[from * G + g], b16 = bi[from * G + g];
const float s = float(s16), b = float(b16);
float square = 0.0f;
for (uint i = 0; i < 64u; ++i) {
  cs[block * 2048u + (i >> 5u) * 1024u + j * 32u + (i & 31u)] = char(int(c[i]) - 128);
  const float v = fma(s, float(c[i]), b);
  square = fma(v, v, square);
}
co[block * 64u + j] = s16;
co[block * 64u + 32u + j] = b16;
// up to the next bf16, after a margin for the FP32 steps above
#define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
const uint to = ((n >> 5u) * 4u + (g & 3u)) * 32u * LS + j * LS + (g >> 2u);
caps[to] = UP16(sqrt(square));
caps[to + G / 4u] = UP16(fabs(s));
const float shifted = fabs(fma(s, 128.0f, b));
caps[to + G / 2u] = UP16(fabs(b));
caps[to + 3u * G / 4u] = UP16(shifted);
"""#

    static let rowsSource = #"""
const uint lane = thread_index_in_simdgroup;
const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
constexpr uint G = uint(K / 64), LS = G;
const uint block = m / uint(R), t = m % uint(R);
const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);
*(device uint4*)(xp + (block * G + g) * uint(64 * R) + (o / 4u) * uint(32 * R) + t * 32u + (o % 4u) * 8u) = raw;
// the engine's octet sum
const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w, s5 = s4 + b.x, s6 = s5 + b.y, s7 = s6 + b.z, s = s7 + b.w;
sp[m * uint(K / 8) + j] = s;
// sizes as bits: x0 x2 x4 x6 | x1 x3 x5 x7
const uint4 u = raw & 0x7fffu, w = (raw >> 16u) & 0x7fffu;
const uint4 top = max(u, w), low = min(select(u, uint4(0x7fffu), u == 0u), select(w, uint4(0x7fffu), w == 0u));
const uint most = max(max(top.x, top.y), max(top.z, top.w)), least = min(min(low.x, low.y), min(low.z, low.w)) >> 7u;
// exponent of the lowest set bit of each value
const uint4 cu = select((u >> 7u) + ctz(u | 128u), uint4(200u), u == 0u), cw = select((w >> 7u) + ctz(w | 128u), uint4(200u), w == 0u);
const bool inside = most == 0u || (most < (187u << 7u) && least > 33u);      // zeros, or all in 2^-93 ... 2^60
// running sums of the positive and of the negative values, and the lowest set bit so far
const float4 pa = max(a, 0.0f), na = max(-a, 0.0f), pb = max(b, 0.0f), nb = max(-b, 0.0f);
const float p2 = pa.x + pa.y, n2 = na.x + na.y, p3 = p2 + pa.z, n3 = n2 + na.z, p4 = p3 + pa.w, n4 = n3 + na.w, p5 = p4 + pb.x, n5 = n4 + nb.x;
const float p6 = p5 + pb.y, n6 = n5 + nb.y, p7 = p6 + pb.z, n7 = n6 + nb.z, p8 = p7 + pb.w, n8 = n7 + nb.w;
const uint u2 = min(cu.x, cw.x), u3 = min(u2, cu.y), u4 = min(u3, cw.y), u5 = min(u4, cu.z), u6 = min(u5, cw.z), u7 = min(u6, cu.w), u8 = min(u7, cw.w);
// A step of the octet sum of x c (pre), or of x alone (walk), rounds only where its columns do not fit 24 bits.
// 255 * 65793 = 2^24 - 1. A sum of x that reads 2^24 units may be a rounded one, so it counts as not fitting.
#define UNIT(c) as_type<float>(((c) - 7u) << 23u)
#define LOSES(side, unit) ((side) > 65793.0f * UNIT(unit) ? (side) : 0.0f)
#define LOSET(side, unit) ((side) >= 16777216.0f * UNIT(unit) ? (side) : 0.0f)
float pre = LOSES(max(p2, n2), u2) + LOSES(max(p3, n3), u3) + LOSES(max(p4, n4), u4) + LOSES(max(p5, n5), u5)
  + LOSES(max(p6, n6), u6) + LOSES(max(p7, n7), u7) + LOSES(max(p8, n8), u8);
pre *= 255.0f;
if ((STEPS & 1) != 0) {
  // Or by spacings: a step that rounds at spacing v uses up a value that is no multiple of v and loses v / 2 at most. 2^es: half the largest
  // spacing of sums up to 255 times the side, in units of 2^-24; all smaller ones count once more.
  const uint es = as_type<uint>(max(p8, n8) * (255.0f * (1.0f + 0x1p-10f))) >> 23u;
  const uint4 fu = select(uint4(0u), uint4(1u), cu + 16u < es) + select(uint4(0u), uint4(1u), cu + 17u < es);
  const uint4 fw = select(uint4(0u), uint4(1u), cw + 16u < es) + select(uint4(0u), uint4(1u), cw + 17u < es);
  const uint lost = fu.x + fu.y + fu.z + fu.w + fw.x + fw.y + fw.z + fw.w;
  pre = min(pre, lost == 0u ? 0.0f : float(lost) * as_type<float>(es << 23u));
}
float walk = LOSET(max(p2, n2), u2) + LOSET(max(p3, n3), u3) + LOSET(max(p4, n4), u4) + LOSET(max(p5, n5), u5)
  + LOSET(max(p6, n6), u6) + LOSET(max(p7, n7), u7) + LOSET(max(p8, n8), u8);
#define SUM8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
#define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));
float mass = p8 + n8, along = fabs(s), total = s, square = dot(a, a) + dot(b, b);
// The engine's product of the octet sum and b is exact where the sum has 16 significant bits, for b has 8.
float times = (STEPS & 2) != 0 && (as_type<uint>(s) & 255u) == 0u ? 0.0f : along;
uint fine = u8;
// An octet's product is in every lane sum from its step on, but for the first (added to 0), in its own rounding and in two levels
// of the tree. The levels above are counted in the product.
const float count = float(uint(K / 256) - max(i, 1u)) + 3.0f, one = (inside ? sqrt(square) + 0x1p-60f : INFINITY) * count;
float ao = one * one;
// the same sums over the first half of the group, read on lane 0 of 8
float half_mass = mass, half_square = square, half_sum = s;
half_mass += simd_shuffle_xor(half_mass, 1);
half_mass += simd_shuffle_xor(half_mass, 2);
half_square += simd_shuffle_xor(half_square, 1);
half_square += simd_shuffle_xor(half_square, 2);
half_sum += simd_shuffle_xor(half_sum, 1);
half_sum += simd_shuffle_xor(half_sum, 2);
SUM8(mass) SUM8(along) SUM8(times) SUM8(total) SUM8(square) SUM8(ao) SUM8(pre) SUM8(walk) LOW8(fine)
// The matrix units, in any order: a rounding at spacing v uses up a value that is no multiple of v and loses v / 2 at most.
// 2^eh: half the largest spacing that sums up to 128 half_mass can have, in units of 2^-24; all smaller ones count once more.
const uint eh = (as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u);
const uint4 hu = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
const uint4 hw = select(uint4(0u), uint4(1u), cw + 16u < eh) + select(uint4(0u), uint4(1u), cw + 17u < eh);
const float off = float(hu.x + hu.y + hu.z + hu.w + hw.x + hw.y + hw.z + hw.w);
float cost = off == 0.0f ? 0.0f : off * as_type<float>(eh << 23u);
SUM8(cost)
if (o == 0u) {
  #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
  const bool whole = mass < 16777216.0f * UNIT(fine);
  const float bias = 2.0f * fabs(total) + fabs(half_sum) + 0x1p-18f * half_mass + (whole ? 0.0f : 3.0f * along + walk);
  device bfloat* to = lim + block * uint(4 * R) * G + (g & 3u) * uint(R) * LS + t * LS + (g >> 2u);
  to[0] = UP16(sqrt(ao) + (sqrt(half_square) + 0x1p-60f));
  to[G / 4u] = UP16(pre + cost);
  to[G / 2u] = UP16(times + walk);
  to[3u * G / 4u] = UP16(bias);
  gx[(block * G + g) * uint(R) + t] = total;
}
const bool odd = simd_any(!inside);
if (lane == 0u) wild[m * uint(K / 256) + i] = odd ? 1 : 0;
"""#

    static let productSource = #"""
// Threadgroups past the last tile form the shared expert's gate logits as they are formed now, a row a SIMD group.
if (threadgroup_position_in_grid.y >= uint(N) / 16u) {
  const uint token = ((threadgroup_position_in_grid.y - uint(N) / 16u) * ((uint(ROWS) + uint(W) - 1u) / uint(W)) + threadgroup_position_in_grid.x) * 4u + simdgroup_index_in_threadgroup;
  if (token < uint(ROWS)) {
    float logit[4] = {};
    qwen4_qmv_rows<bfloat, 8, 64, PACKS, 2048, 1>(x + token * 2048u, w_l, s_l, b_l, 0, thread_index_in_simdgroup, logit);
    const float r = simd_sum(logit[0]);
    if (thread_index_in_simdgroup == 0u) yl[token] = bfloat(r);
  }
  return;
}
const uint r0=uint(W)*threadgroup_position_in_grid.x;
auto xp=xp0+r0*2048u;
auto gx=gx0+r0*32u;
auto lim=lim0+r0*128u;
auto sp=sp0+r0*256u;
auto wild=wild0+r0*8u;
const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, nt = threadgroup_position_in_grid.y;
constexpr uint C = uint(W) / 8u, G = uint(K / 64), LS = G, P = uint(K / 256), Words = uint(W) / 2u;
const uint block = nt >> 1u, j0 = (nt & 1u) * 16u;
constexpr auto desc = matmul2d_descriptor(W, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
using AT = tensor<device bfloat, extents<int32_t, 32, W>, tensor_inline>;
using YT = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
#define ALL _Pragma("clang loop unroll(full)")
#define EACH ALL for (uint c = 0; c < C; ++c)
ushort ni[C], mi[C];
float4 run[C], tot[C];      // sizes of the running sums, and the node's value
float most[C];      // 3 x the largest of a vector's four running sums, added up
EACH {
  const auto at = d.get_multidimensional_index(uint16_t(4 * c));
  ni[c] = ushort(at[0]);
  mi[c] = ushort(at[1]);
  tot[c] = 0.0f;
  most[c] = 0.0f;
}
_Pragma("clang loop unroll(disable)")
for (uint i = 0; i < G / 4u; ++i) {
  const uint g = 4u * i + p, wb = block * G + g;
  #define RUN(h) { \
    AT as(const_cast<device bfloat*>(xp) + g * uint(64 * W) + (h) * uint(32 * W), extents<int32_t, 32, W>()); \
    YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u + j0 * 32u, extents<int32_t, 32, 16>()); \
    op.run(as, ys, d); }
  RUN(0u)
  float4 s[C], bp[C];
  float gm[C];
  EACH {
    const device bfloat* cf = co + wb * 64u + j0 + ni[c];
    s[c] = float4(*(const device bfloat4*)cf);
    bp[c] = fma(s[c], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
    gm[c] = gx[g * uint(W) + mi[c]];
  }
  EACH tot[c] = fma(FOUR(d), s[c], tot[c]);
  RUN(1u)
  EACH {
    tot[c] = fma(gm[c], bp[c], fma(FOUR(d), s[c], tot[c]));
    const float4 z = fabs(tot[c]);
    most[c] = fma(max(max(z.x, z.y), max(z.z, z.w)), 3.0f, most[c]);
  }
}
{
  // this node's part of row factors x column factors
  using LT = tensor<device bfloat, extents<int32_t, int(LS), W>, tensor_inline>;
  using ZT = tensor<device bfloat, extents<int32_t, int(LS), 16>, tensor_inline>;
  LT l0(const_cast<device bfloat*>(lim) + p * uint(W) * LS, extents<int32_t, int(LS), W>());
  ZT z0(const_cast<device bfloat*>(caps) + (block * 4u + p) * 32u * LS + j0 * LS, extents<int32_t, int(LS), 16>());
  constexpr auto small = matmul2d_descriptor(W, 16, int(LS), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<small, execution_simdgroup> bop;
  auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
  bop.run(l0, z0, e);
  EACH {
    // Both products must place their results alike and four outputs of a row together; if not, everything is open.
    bool alike = true;
    ALL for (uint16_t j = 0; j < 4; ++j) {
      const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
      alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
    }
    run[c] = most[c] + (alike ? 0.0f : INFINITY) + fabs(tot[c]) + FOUR(e);
  }
}
// The first SIMD group adds the nodes as the engine does and marks the open outputs: bit 16 m + n of the tile.
threadgroup float4 value[4 * C * 32], size[4 * C * 32];
threadgroup uint marked[Words];
threadgroup bfloat4 formed[4 * uint(W)];
EACH {
  value[(p * C + c) * 32u + lane] = tot[c];
  size[(p * C + c) * 32u + lane] = run[c];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p == 0u) {
  uint bits[Words];
  ALL for (uint j = 0; j < Words; ++j) bits[j] = 0u;
  EACH {
    #define NODE(of, q) of[((q) * C + c) * 32u + lane]
    const float4 l = tot[c] + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
    const float4 all = run[c] + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
    formed[uint(mi[c]) * 4u + ni[c] / 4u] = bfloat4(v);
    const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-6f));
    const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
    const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
    const uint at = uint(mi[c]) * 16u + ni[c], four = (bit.x | bit.y | bit.z | bit.w) << (at & 31u);
    ALL for (uint j = 0; j < Words; ++j) bits[j] |= j == (at >> 5u) ? four : 0u;
  }
  ALL for (uint j = 0; j < Words; ++j) {
    const uint all = simd_or(bits[j]);
    if (lane == j) marked[j] = all;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint turn = 0u;
const uint half_block = ((lane >> 2u) & 1u) * 32u, column = (lane & 3u) * 8u;
_Pragma("clang loop unroll(disable)")
for(uint word=0;word<Words && r0+2u*word<uint(ROWS);++word){
  uint wordBits=simd_broadcast_first(marked[word]);
  _Pragma("clang loop unroll(disable)")
  while(wordBits!=0u) {
    const uint at = word * 32u + ctz(wordBits), m = at >> 4u, n = at & 15u;
    wordBits &= wordBits - 1u;
    if ((turn++ & 3u) != p) continue;
    // a value outside 2^-93 ... 2^60: codes are then read as they are
    const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
    uint2 ww[P];
    uint4 xw[P];
    float s1[P], b1[P], sm[P], sum = 0.0f;
    ALL for (uint i = 0; i < P; ++i) {
      const uint g = 4u * i + (lane >> 3u), wb = block * G + g;
      ww[i] = *(const device uint2*)(cs + (wb * 64u + half_block + j0 + n) * 32u + column) ^ 0x80808080u;
      xw[i] = *(const device uint4*)(xp + (g * uint(2 * W) + (half_block >> 5u) * uint(W) + m) * 32u + column);
      s1[i] = float(co[wb * 64u + j0 + n]);
      b1[i] = float(co[wb * 64u + 32u + j0 + n]);
      sm[i] = sp[m * uint(K / 8) + i * 32u + lane];
    }
    #define FORM(STEP) ALL for (uint i = 0; i < P; ++i) { \
      const uint a = i; \
      const uint2 wv = ww[i]; \
      const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \
      STEP }
    #define CHAIN(c0, c1, c2, c3, c4, c5, c6, c7) \
      float r = e.x * c0; r = fma(e.y, c1, r); r = fma(e.z, c2, r); r = fma(e.w, c3, r); \
      r = fma(f.x, c4, r); r = fma(f.y, c5, r); r = fma(f.z, c6, r); r = fma(f.w, c7, r);
    // A code byte as the low bits of a half is c 2^-24, exact, and the scale takes the 2^24 back.
    #define SMALL \
      const uint2 ev = wv & 0x00FF00FFu, od = (wv >> 8u) & 0x00FF00FFu; \
      const half2 h0 = as_type<half2>(ev.x), h1 = as_type<half2>(od.x), h2 = as_type<half2>(ev.y), h3 = as_type<half2>(od.y); \
      CHAIN(float(h0.x), float(h1.x), float(h0.y), float(h1.y), float(h2.x), float(h3.x), float(h2.y), float(h3.y)) \
      sum += fma(s1[a] * 0x1p24f, r, sm[i] * b1[a]);
    #define PLAIN \
      const float4 c = float4(as_type<uchar4>(wv.x)), d = float4(as_type<uchar4>(wv.y)); \
      CHAIN(c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w) \
      sum += fma(s1[a], r, sm[i] * b1[a]);
    if (!odd) FORM(SMALL) else FORM(PLAIN)
    ALL for (ushort j = 1; j < 32; j *= 2) sum += simd_shuffle_xor(sum, j);
    if (lane == 0u) ((threadgroup bfloat*)formed)[m * 16u + n] = bfloat(sum);
  }
}
// Both factors of every activation are settled or formed again by now.
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint me = p * 32u + lane; me < 8u * uint(W); me += 128u) {
  const uint m = me >> 3u, c = me & 7u;
  if (r0 + m >= uint(ROWS)) break;
  const threadgroup bfloat* both = (const threadgroup bfloat*)formed + m * 16u;
  const bfloat gate = both[c], open = bfloat(Qwen4SharedSigmoid()(gate)), half_way = gate * open;
  act[(r0 + m) * 512u + nt * 8u + c] = half_way * both[8u + c];
}
"""#
}
