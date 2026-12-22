// Copyright © 2026 Eigen Labs.
//
// The shared expert's down projection (512 -> 2048, 8-bit, groups of 128) of a 128-row window on the GPU's matrix units, with the engine's bits.
//
// The matrix units add in another order than the engine. A tile forms its outputs and a bound D on the difference to the engine's order. Where
// v - D and v + D round to the same bf16 the value stands; the same SIMD group forms the others again in the engine's order. So there are two
// launches, a rows' pass and the tiles, and both run beside the routed experts' own. The method is that of `Qwen4ExpSettledQ8`.
// A tile is 16 rows x 32 outputs, one SIMD group.
//
// Only at 128 rows: at 104 the best form saved under 3 % of the two launches, at 24 the rows' pass would add a wait.
// The bound counts half a spacing for each loss of a sum on the units, so nothing here serves where they do not round to nearest.
//
// `DARKBLOOM_QWEN4_SETTLED_SHARED_DOWN` (default `0`): `0` off, `1` on if it wins the race at load, `force` on without the race.
// Load log: `[qwen4-settled-shared]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledShared {
    typealias Launch = MLXFast.MLXFastKernel.Launch
    typealias Bank = Qwen4ExpWideWindow.MatrixBank
    typealias Table = [Bank.Key: [MLXArray]]

    static let k = 512, n = 2048, groups = 4, width = 128
    static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SHARED_DOWN"] ?? "0").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = ["1", "on", "true", "yes", "force"].contains(mode)

    struct Plan {
        fileprivate let rows: Launch, product: Launch
        fileprivate let tables: Table

        /// The rows' pass: rows in blocks, sums of x, row factors, octet sums.
        func pack(_ x: MLXArray) -> [MLXArray]? {
            guard x.dtype == .bfloat16, x.size == width * k else { return nil }
            let r = rows([x])
            return r.count == 4 ? r : nil
        }
        /// Output [128, 2048]. `bank`: weight, scales, biases as the checkpoint has them. `bound`: the layer's tables, looked up before a trace.
        func project(_ r: [MLXArray], _ bank: [MLXArray], bound: [MLXArray]? = nil) -> MLXArray? {
            guard r.count == 4, bank.count == 3, let t = bound ?? table(bank), t.count == 3 else { return nil }
            Qwen4ExpServedLog.note(.q8, "settled, shared expert", (k, n, width))
            return product([r[0], r[1], r[2]] + t + [r[3]] + bank).first
        }
        func table(_ bank: [MLXArray]) -> [MLXArray]? { Bank.key(bank[0], bank[1], bank[2]).flatMap { tables[$0] } }
    }

    static func makePlan(tables: Table) -> Plan {
        let w = width, across = w / 16
        return Plan(
            rows: MLXFast.metalKernel(
                name: "qwen4_settled_shared_rows", inputNames: ["x"], outputNames: ["xp", "gx", "lim", "sp"], source: rowsSource,
                header: "using namespace metal;\n", ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("W", w)], grid: (k / 8, w, 1), threadGroup: (k / 8, 4, 1),
                outputShapes: [[w * k], [w * groups], [w * 16], [w, k / 8]], outputDTypes: [.bfloat16, .float32, .bfloat16, .float32]),
            product: MLXFast.metalKernel(
                name: "qwen4_settled_shared_product",
                inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "sp", "w", "sc", "bi"], outputNames: ["y"],
                source: productSource, header: matrixHeader, ensureRowContiguous: true
            ).prepare(
                template: [("K", k), ("N", n), ("W", w)], grid: (32 * across, n / 32, 1), threadGroup: (32, 1, 1),
                outputShapes: [[w, n]], outputDTypes: [.bfloat16]),
            tables: tables)
    }

    // MARK: Tables and checks, at load

    /// Codes less 128 in blocks, scale and bias of each group, 16 column factors an output: 1.09 MiB a layer.
    static let tableBytes = n * k + n * groups * 2 * 2 + n * 16 * 2

    /// Tables of all layers; nil without room.
    static func pack(_ layers: [[MLXArray]]) throws -> Table? {
        let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
        guard Memory.activeMemory + (layers.count + 4) * tableBytes <= cap / 10 * 8 else { return nil }
        let launch = MLXFast.metalKernel(
            name: "qwen4_settled_shared_tables", inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"], source: tableSource,
            header: "using namespace metal;\n", ensureRowContiguous: true
        ).prepare(
            template: [("K", k), ("N", n)], grid: (k / 32, n, 1), threadGroup: (k / 32, 4, 1),
            outputShapes: [[n * k], [n * groups * 2], [n * 16]], outputDTypes: [.int8, .bfloat16, .bfloat16])
        var out = Table()
        for bank in layers {
            let t = launch(bank)
            guard t.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return nil }
            try checkedEval(t)
            out[key] = t
        }
        return out
    }

    /// The plan if every layer gives the bits of `present` on every kind of input; nil otherwise.
    static func plan(layers: [[MLXArray]], tables: Table, present: (MLXArray, [MLXArray]) -> MLXArray?) throws -> Plan? {
        let plan = makePlan(tables: tables), kinds = Qwen4ExpSettledGateUp.probes(w: width, k: k)
        try checkedEval(kinds)
        for bank in layers {
            var equal = [MLXArray]()
            for x in kinds {
                guard let now = present(x, bank), let r = plan.pack(x), let next = plan.project(r, bank), now.size == width * n else { return nil }
                equal.append(Qwen4ExpSettledGateUp.same(now, next))
            }
            try checkedEval(equal)
            guard equal.allSatisfy({ $0.item(Bool.self) }) else { return nil }
        }
        return plan
    }

    static func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-shared] \(k)x\(n) \(text)\n".utf8)) }

    // MARK: Metal

    static let tableSource = """
        // Once a layer. Outputs in blocks of 32, columns in halves of 32: codes less 128; scale and bias of each group of 128;
        // 16 column factors of the bound: 8 norms (64 columns each), 4 scales, 4 biases.
        const uint h = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u, block = n >> 5u;      // 16 halves, 2048 outputs
        static_assert(K == 512 && N % 32 == 0, "512 columns, groups of 128");
        const device uchar* c = (const device uchar*)w + n * 512u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 32u; ++i) cs[(block * 16u + h) * 1024u + j * 32u + i] = char(int(c[h * 32u + i]) - 128);
        const uint g = h >> 2u;
        const bfloat s16 = sc[n * 4u + g], b16 = bi[n * 4u + g];
        const float s = float(s16), b = float(b16);
        // up to the next bf16, after a margin for the FP32 steps above
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
        if ((h & 1u) == 0u) {
          float square = 0.0f;
          for (uint i = 0; i < 64u; ++i) {
            const float v = fma(s, float(c[h * 32u + i]), b);
            square = fma(v, v, square);
          }
          caps[(block * 32u + j) * 16u + (h >> 1u)] = UP16(sqrt(square));
        }
        if ((h & 3u) == 0u) {
          co[(block * 4u + g) * 64u + j] = s16;
          co[(block * 4u + g) * 64u + 32u + j] = b16;
          caps[(block * 32u + j) * 16u + 8u + g] = UP16(fabs(s));
          caps[(block * 32u + j) * 16u + 12u + g] = UP16(max(fabs(b), fabs(fma(s, 128.0f, b))));
        }
        """

    static let rowsSource = """
        // One thread takes eight neighbouring values of x; 16 lanes are a group of 128, four of them a half of 32.
        const uint lane = thread_index_in_simdgroup, j = thread_position_in_grid.x, m = thread_position_in_grid.y, g = j >> 4u;
        static_assert(K == 512, "512 columns, groups of 128");
        const uint tile = m / 16u, t = m % 16u;
        const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * 512u + j * 8u) : uint4(0u);
        *(device uint4*)(xp + (tile * 16u + (j >> 2u)) * 512u + t * 32u + (j & 3u) * 8u) = raw;
        // the engine's octet sum
        const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
        const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w, s5 = s4 + b.x, s6 = s5 + b.y, s7 = s6 + b.z, s = s7 + b.w;
        if (m < uint(W)) sp[m * 64u + j] = s;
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
        float walk = LOSET(max(p2, n2), u2) + LOSET(max(p3, n3), u3) + LOSET(max(p4, n4), u4) + LOSET(max(p5, n5), u5)
          + LOSET(max(p6, n6), u6) + LOSET(max(p7, n7), u7) + LOSET(max(p8, n8), u8);
        #define TO4(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
        #define TO16(v) v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
        float mass = p8 + n8, along = fabs(s), part = s, square = inside ? dot(a, a) + dot(b, b) : INFINITY;
        uint fine = u8;
        TO4(mass) TO4(part) TO4(square)      // of a half
        // The matrix units, in any order: a rounding at spacing v uses up a value that is no multiple of v and loses v / 2 at most.
        // 2^eh: half the largest spacing that sums up to 128 mass can have, in units of 2^-24; all smaller ones count once more.
        const uint eh = as_type<uint>(mass * (128.0f + 0x1p-3f)) >> 23u;
        const uint4 hu = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
        const uint4 hw = select(uint4(0u), uint4(1u), cw + 16u < eh) + select(uint4(0u), uint4(1u), cw + 17u < eh);
        const uint off = hu.x + hu.y + hu.z + hu.w + hw.x + hw.y + hw.z + hw.w;
        float cost = off == 0u ? 0.0f : float(off) * as_type<float>(eh << 23u);
        TO4(cost) TO16(cost) TO4(along) TO16(along) TO4(pre) TO16(pre) TO4(walk) TO16(walk)
        fine = min(fine, simd_shuffle_xor(fine, 1)); fine = min(fine, simd_shuffle_xor(fine, 2));
        fine = min(fine, simd_shuffle_xor(fine, 4)); fine = min(fine, simd_shuffle_xor(fine, 8));
        // lane 0 of 16: its own half, then the other three
        const float q2 = simd_shuffle_xor(square, 4), q3 = simd_shuffle_xor(square, 8), q4 = simd_shuffle_xor(square, 12);
        const float t2 = simd_shuffle_xor(part, 4), t3 = simd_shuffle_xor(part, 8), t4 = simd_shuffle_xor(part, 12);
        TO16(mass)
        if ((lane & 15u) == 0u) {
          const float l2 = part + t2, l3 = l2 + t3, total = l3 + t4;
          gx[(tile * 4u + g) * 16u + t] = total;
          if (m < uint(W)) {
            #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
            // Six times each octet's product: its own rounding, its lane's sum, four levels of the tree. Then the steps before a group's last.
            // 2^-56 pays for the squares below 2^-126, which flush to 0.
            device bfloat* to = lim + m * 16u;
            to[2u * g] = UP16(6.0f * sqrt(square + q2) + sqrt(q2) + 0x1p-56f);
            to[2u * g + 1u] = UP16(6.0f * sqrt(q3 + q4) + sqrt(4.0f * q3 + 9.0f * q4) + 0x1p-56f);
            to[8u + g] = UP16(255.0f * pre + cost);
            const bool whole = mass <= 0x1.fffp23f * UNIT(fine);      // then no sum of these values rounds
            const float sums = 2.0f * fabs(total) + fabs(part) + fabs(l2) + fabs(l3) + 0x1p-18f * mass + (whole ? 0.0f : 5.0f * along + walk);
            to[12u + g] = UP16(along + walk + sums);
          }
        }
        """

    static let matrixHeader = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        """

    static let productSource = """
        // A SIMD group forms 16 rows x 32 outputs. A group of 128 columns is five fused steps: s times the matrix units' dots of 32 columns, four times,
        // and (b + 128 s) sum x. The bound D on the difference to the engine's order decides which outputs the same SIMD group forms again, in that order.
        const uint lane = thread_index_in_simdgroup, mt = threadgroup_position_in_grid.x, nt = threadgroup_position_in_grid.y;
        constexpr uint C = 4u;      // a lane holds C vectors of four outputs
        static_assert(K == 512 && N % 32 == 0, "512 columns, groups of 128");
        constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto small = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        matmul2d<small, execution_simdgroup> bop;
        using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
        using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
        using LT = tensor<device bfloat, extents<int32_t, 16, 16>, tensor_inline>;
        using ZT = tensor<device bfloat, extents<int32_t, 16, 32>, tensor_inline>;
        threadgroup uint marks[16];
        auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
        #define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
        #define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
        ushort ni[C], mi[C];
        float4 v[C], run[C];      // the value, and the sizes of its running sums
        EACH {
          const auto at = d.get_multidimensional_index(uint16_t(4 * c));
          ni[c] = ushort(at[0]);
          mi[c] = ushort(at[1]);
          v[c] = run[c] = 0.0f;
        }
        _Pragma("clang loop unroll(disable)")
        for (uint g = 0; g < 4u; ++g) {
          // Vector c of a lane: outputs c / 2, row c % 2 (checked below).
          float4 s[2], bp[2];
          float gm[2];
          _Pragma("clang loop unroll(full)")
          for (uint h = 0; h < 2u; ++h) {
            const device bfloat* cf = co + (nt * 4u + g) * 64u + ni[2u * h];
            s[h] = float4(*(const device bfloat4*)cf);
            bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
            gm[h] = gx[(mt * 4u + g) * 16u + mi[h]];
          }
          _Pragma("clang loop unroll(disable)")
          for (uint h = 0; h < 4u; ++h) {
            AT as(const_cast<device bfloat*>(xp) + (mt * 16u + 4u * g + h) * 512u, extents<int32_t, 32, 16>());
            YT ys(const_cast<device int8_t*>(cs) + (nt * 16u + 4u * g + h) * 1024u, extents<int32_t, 32, 32>());
            op.run(as, ys, d);
            EACH v[c] = fma(FOUR(d), s[c >> 1u], v[c]);
          }
          EACH {
            v[c] = fma(gm[c & 1u], bp[c >> 1u], v[c]);
            run[c] += fabs(v[c]);
          }
        }
        uint bits[16];
        bool misplaced = false;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 16u; ++j) bits[j] = 0u;
        {
          // row factors x column factors
          LT l0(const_cast<device bfloat*>(lim) + mt * 256u, extents<int32_t, 16, 16>());
          ZT z0(const_cast<device bfloat*>(caps) + nt * 512u, extents<int32_t, 16, 32>());
          auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
          bop.run(l0, z0, e);
          EACH {
            // Both products must place their results alike, and as assumed above; if not, the whole tile is open.
            bool alike = ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u];
            _Pragma("clang loop unroll(full)")
            for (uint16_t j = 0; j < 4; ++j) {
              const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
              alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
            }
            const float4 D = (5.0f * run[c] + fabs(v[c]) + FOUR(e)) * (0x1p-24f * (1.0f + 0x1p-6f));
            const bool4 same = (as_type<ushort4>(bfloat4(v[c] - D)) == as_type<ushort4>(bfloat4(v[c] + D))) && D > 0x1p-100f && D < INFINITY;
            misplaced = misplaced || !alike;
            const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
            const uint four = (bit.x | bit.y | bit.z | bit.w) << ni[c], row = mt * 16u + mi[c];
            if (row < uint(W)) *(device bfloat4*)(y + row * uint(N) + nt * 32u + ni[c]) = bfloat4(v[c]);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 16u; ++j) bits[j] |= j == mi[c] ? four : 0u;
          }
        }
        const uint every = simd_any(misplaced) ? ~0u : 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 16u; ++j) {
          const uint all = simd_or(bits[j]) | every;
          if (lane == 0u) marks[j] = mt * 16u + j < uint(W) ? all : 0u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        // Open outputs in the engine's order: 32 lanes, two octets each, then the lanes in pairs. Any x, any factor.
        _Pragma("clang loop unroll(disable)")
        for (uint j = 0; j < 16u; ++j) {
          uint left = marks[j];
          if (left == 0u) continue;
          const uint row = mt * 16u + j;
          float4 xv[4];
          float sm[2];
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 2u; ++i) {
            const uint4 raw = *(const device uint4*)(xp + (mt * 16u + 8u * i + (lane >> 2u)) * 512u + j * 32u + (lane & 3u) * 8u);
            xv[2u * i] = float4(as_type<bfloat4>(raw.xy));
            xv[2u * i + 1u] = float4(as_type<bfloat4>(raw.zw));
            sm[i] = sp[row * 64u + i * 32u + lane];
          }
          _Pragma("clang loop unroll(disable)")
          while (left != 0u) {
            const uint n = nt * 32u + ctz(left);
            left &= left - 1u;
            float sum = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 2u; ++i) {
              const uint2 wv = *(const device uint2*)((const device uchar*)w + n * 512u + i * 256u + 8u * lane);
              const uint at = n * 4u + (lane >> 4u) + 2u * i;
              const float4 e = xv[2u * i], f = xv[2u * i + 1u], c = float4(as_type<uchar4>(wv.x)), k = float4(as_type<uchar4>(wv.y));
              float r = e.x * c.x;
              r = fma(e.y, c.y, r); r = fma(e.z, c.z, r); r = fma(e.w, c.w, r);
              r = fma(f.x, k.x, r); r = fma(f.y, k.y, r); r = fma(f.z, k.z, r); r = fma(f.w, k.w, r);
              sum += fma(float(sc[at]), r, sm[i] * float(bi[at]));
            }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(2));
            sum += simd_shuffle_xor(sum, ushort(4));
            sum += simd_shuffle_xor(sum, ushort(8));
            sum += simd_shuffle_xor(sum, ushort(16));
            if (lane == 0u) y[row * uint(N) + n] = bfloat(sum);
          }
        }
        """
}
