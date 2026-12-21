// Copyright © 2026 Eigen Labs.
//
// The routed experts' front (gate and up) for 104 and 128 rows, with the busy experts on the GPU's matrix units.
//
// A few experts take most of a wide window's slots: about 120 of the 256 are used, and some 28 tiles of up to 32 slots
// of one expert hold nearly two thirds of the slots. The present packets of four slots read each weight word again for
// every four rows; there the front is limited by its arithmetic, not by memory. Here one launch cuts every expert's
// slots into tiles of 32 and 16 rows for the matrix units and leaves the rest to the present packets. The three
// launches share no output and run side by side; `finish` puts their results into the front's one output.
//
// As in `Qwen4ExpAccelQ8` the matrix units add in their own order, so each result carries an allowance for that. Where
// it could change the bf16 value, `finish` computes the sum again in the packets' order.
//
// `DARKBLOOM_QWEN4_WIDE_FRONT_ACCEL=0` turns it off.
//
// S = 8 W slots, slot = 8 token + rank. p = a slot's place when all are ordered by expert; the order within one expert
// is free, as in the present route, and all outputs of one launch agree on it.
//   route:   ids u32 [W, 8]
//            -> jobs, slots, job_count: the packets of all slots, as `Qwen4ExpWideGroupTail.routeLaunch` makes them, for the tail
//               jobs2, slots2, count2: the same for the slots without a tile
//               tiles32 u32 [W / 2, 2], tiles16 u32 [W, 2]: expert | first of its packets in `jobs` << 8, first p | rows << 16; tile_count u32 [2]
//               place u32 [S]: p | expert << 16 | a tile of 16 << 30 | a tile << 31
//   rows:    x bf16 [1, W, 2048], place -> top u8 [S + 32, 2048], rest bf16 [S + 32, 2048], grp f32 [S + 32, 32, 4], lim bf16 [S + 32, 96], by p
//   tiles:   top, rest, grp, lim, w_r, coef, caps, tiles, tile_count -> y1 bf16 [S, 1024], mask u8 [S, 256]; for 32 and for 16 rows
//   finish:  xs, sums, w_r, s_r, b_r, place, yr (packets), y16, m16, y32, m32 -> y bf16 [S, 512]
import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpAccelFront {
    typealias Launch = MLXFast.MLXFastKernel.Launch

    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FRONT_ACCEL")
    static let widths = [104, 128]
    /// Slots of one expert that make a tile. 8 ... 17: `route` holds at most W tiles of 16 rows.
    static let least = 14

    // MARK: Tables

    /// One layer's immutable tables, made once at load.
    struct Table {
        let coef: MLXArray  // [256][N / 32][K / 64][32 scales, 32 biases, 32 code sums], 16 bits each
        let caps: MLXArray  // [256][N][96] bf16, rounded up
    }

    struct Tables {
        private let stream: StreamOrDevice
        private let snapshots: [MLXArray]  // held, so that an identity stays its own
        private let entries: [Qwen4ExpWideWindow.MatrixBank.Key: Table]

        func lookup(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Table? {
            guard stream == .default, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b) else { return nil }
            return entries[id]
        }

        /// nil when a layer's coefficients are outside the range the allowance was derived for, or without room.
        static func make(_ banks: [[MLXArray]]) throws -> Tables? {
            let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), each = 256 * 1024 * 96 * 2 * 2
            guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
                Memory.activeMemory + (banks.count + 2) * each + min(25 << 30, cap / 3) < cap
            else { return nil }
            var entries = [Qwen4ExpWideWindow.MatrixBank.Key: Table](), snapshots = [MLXArray]()
            for bank in banks {
                guard bank.count == 12 else { return nil }
                let (w, s, b) = (bank[9], bank[10], bank[11])
                guard w.dtype == .uint32, w.shape == [256, 1024, 256], s.shape == [256, 1024, 32], b.shape == s.shape,
                    s.dtype == .bfloat16, b.dtype == .bfloat16, let id = Qwen4ExpWideWindow.MatrixBank.key(w, s, b)
                else { return nil }
                if entries[id] != nil { continue }
                func within(_ a: MLXArray) -> MLXArray {
                    let size: MLXArray = abs(a.asType(.float32))
                    return all((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256))))
                }
                let inside = within(s) .&& within(b), out = columns([w, s, b])
                guard out.count == 2 else { return nil }
                try checkedEval(out + [inside])
                guard inside.item(Bool.self) else { return nil }
                for source in [w, s, b] {
                    var context = mlx_array_new()
                    guard mlx_array_set(&context, source.ctx) == 0 else { mlx_array_free(context); return nil }
                    snapshots.append(MLXArray(context))
                }
                entries[id] = Table(coef: out[0], caps: out[1])
            }
            return Tables(stream: .default, snapshots: snapshots, entries: entries)
        }
    }

    // MARK: One width

    struct Routed {
        let all: [MLXArray]  // the tail's packets: jobs, slots, job_count
        let left: [MLXArray]  // the packets of the slots without a tile
        let tiles32, tiles16, count, place: MLXArray
    }

    struct Plan {
        let rows: Int
        let route, prep, tile32, tile16, finish: Launch
        let tables: Tables
        /// Resolved before a trace, where arrays have no identity.
        var bound: Table?

        func table(_ w: MLXArray, _ s: MLXArray, _ b: MLXArray) -> Table? { bound ?? tables.lookup(w, s, b) }

        func routed(_ ids: MLXArray) -> Routed? { Qwen4ExpAccelFront.routed(route, ids) }

        /// The tiles' results, and the packets without a tile, to be launched after them. The order counts: packets first take a
        /// quarter more time than the present front, tiles first a tenth less. `depends` fixes it without a barrier: it hands on
        /// the packets' own buffer, which the tiles do not write. In the same way the rows wait for `ready`, what the packets
        /// and the shared expert read: made any later, it would put a barrier between the tiles and the packets.
        func tiles(_ x: MLXArray, after ready: [MLXArray], w: MLXArray, _ r: Routed, _ t: Table) -> (done: [MLXArray], left: [MLXArray])? {
            let v = prep([x, depends(input: r.place, dependencies: ready)])
            guard v.count == 4 else { return nil }
            let large = tile32(v + [w, t.coef, t.caps, r.tiles32, r.count])
            guard large.count == 2 else { return nil }
            let small = tile16(v + [w, t.coef, t.caps, depends(input: r.tiles16, dependencies: [large[0]]), r.count])
            guard small.count == 2 else { return nil }
            return (small + large, [depends(input: r.left[0], dependencies: [small[0]])] + r.left[1...])
        }

        /// `packed`: the present packets' output over `tiles(...).left`.
        func join(_ done: [MLXArray], packed: MLXArray, scaled: [MLXArray], bank: [MLXArray], _ r: Routed) -> MLXArray? {
            Qwen4ExpServedLog.note(.front, "matrix units, then packets", (2048, 1024, rows))
            return finish(scaled + bank + [r.place, packed] + done).first
        }
    }

    static func routed(_ route: Launch, _ ids: MLXArray) -> Routed? {
        let r = route([ids])
        guard r.count == 10 else { return nil }
        return Routed(all: Array(r[0 ..< 3]), left: Array(r[3 ..< 6]), tiles32: r[6], tiles16: r[7], count: r[8], place: r[9])
    }

    static func makePlan(rows w: Int, tables: Tables) -> Plan? {
        guard enabled, widths.contains(w), (8 ... 17).contains(least) else { return nil }
        let s = 8 * w, jobs = (s + 768) / 4
        func tile(_ m: Int) -> Launch {
            tileKernel.prepare(
                template: [("K", 2048), ("MT", m), ("NT", tileColumns), ("SG", 2)],
                grid: (64 * (m == 32 ? w / 2 : w), 1024 / tileColumns, 1), threadGroup: (64, 1, 1),
                outputShapes: [[s, 1024], [s, 256]], outputDTypes: [.bfloat16, .uint8])
        }
        return Plan(
            rows: w,
            route: routeKernel.prepare(
                template: [("W", w), ("R", least)], grid: (32, 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[jobs], [2 * jobs], [1], [jobs], [2 * jobs], [1], [w / 2, 2], [w, 2], [2], [s]],
                outputDTypes: Array(repeating: .uint32, count: 10)),
            prep: rowsKernel.prepare(
                grid: (128 * w, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[s + 32, 2048], [s + 32, 2048], [s + 32, 32, 4], [s + 32, 96]],
                outputDTypes: [.uint8, .bfloat16, .float32, .bfloat16]),
            tile32: tile(32), tile16: tile(16),
            finish: finishKernel.prepare(
                grid: (32, s, 4), threadGroup: (32, 1, 1),
                outputShapes: [[s, 512]], outputDTypes: [.bfloat16]),
            tables: tables)
    }

    // MARK: Kernels

    /// One threadgroup of 256 threads, one for each expert. A slot's place in its expert is an atomic ticket.
    static let routeSource = """
        constexpr uint SLOTS = uint(W) * 8u, PASSES = (SLOTS + 255u) / 256u, ROOM = SLOTS + 3u * 256u;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = sg * 32u + lane;
        threadgroup atomic_uint counts[256];
        threadgroup uint4 base[256], totals[8];           // packets, slots, packets without a tile, tiles of 32 | of 16 << 16
        threadgroup ushort4 full[ROOM / 4u], left[ROOM / 4u];
        for (uint k = tid; k < ROOM / 4u; k += 256u) { full[k] = ushort4(0); left[k] = ushort4(0); }
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert[PASSES], pos[PASSES];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < PASSES; ++q) {
          const uint at = tid + 256u * q;
          expert[q] = 0u; pos[q] = 0u;
          if (at < SLOTS) {
            expert[q] = ids[at] & 255u;
            pos[q] = atomic_fetch_add_explicit(&counts[expert[q]], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Whole tiles of 32 first. Of what is over, more than 16 slots are another tile of 32 and R or more one of 16.
        const uint count = atomic_load_explicit(&counts[tid], memory_order_relaxed), whole = count / 32u, over = count & 31u;
        const uint wide = whole + (over > 16u ? 1u : 0u), slim = over <= 16u && over >= uint(R) ? 1u : 0u, kept = over < uint(R) ? over : 0u;
        const uint4 here = uint4((count + 3u) / 4u, count, (kept + 3u) / 4u, wide | (slim << 16u));
        const uint4 offset = simd_prefix_exclusive_sum(here);
        if (lane == 31u) totals[sg] = offset + here;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 before = simd_prefix_exclusive_sum(lane < 8u ? totals[lane] : uint4(0u));
        const uint4 first = simd_broadcast(before, ushort(sg)) + offset;
        if (tid == 8u) {
          job_count[0] = before.x; count2[0] = before.z;
          tile_count[0] = before.w & 65535u; tile_count[1] = before.w >> 16u;
        }
        base[tid] = first;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < PASSES; ++q) {
          const uint at = tid + 256u * q;
          if (at < SLOTS) {
            const uint e = expert[q], held = atomic_load_explicit(&counts[e], memory_order_relaxed), last = held & 31u;
            const uint tiled = held - (last < uint(R) ? last : 0u);
            const uint4 b = base[e];
            ((threadgroup ushort*)full)[4u * b.x + pos[q]] = ushort(at);
            uint to = (b.y + pos[q]) | (e << 16u);
            if (pos[q] >= tiled) ((threadgroup ushort*)left)[4u * b.z + pos[q] - tiled] = ushort(at);
            else to |= last <= 16u && pos[q] >= held - last ? 3u << 30u : 1u << 31u;
            place[at] = to;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < here.x; ++q) {
          jobs[first.x + q] = (tid << 8u) | min(4u, count - 4u * q);
          ((device uint2*)slots)[first.x + q] = as_type<uint2>(full[first.x + q]);
        }
        for (uint q = 0; q < here.z; ++q) {
          jobs2[first.z + q] = (tid << 8u) | min(4u, kept - 4u * q);
          ((device uint2*)slots2)[first.z + q] = as_type<uint2>(left[first.z + q]);
        }
        for (uint q = 0; q < wide; ++q)
          ((device uint2*)tiles32)[(first.w & 65535u) + q] = uint2(tid | ((first.x + 8u * q) << 8u), (first.y + 32u * q) | (min(32u, count - 32u * q) << 16u));
        if (slim != 0u) ((device uint2*)tiles16)[first.w >> 16u] = uint2(tid | ((first.x + 8u * whole) << 8u), (first.y + 32u * whole) | (over << 16u));
        """
    private static let routeKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_route", inputNames: ["ids"],
        outputNames: ["jobs", "slots", "job_count", "jobs2", "slots2", "count2", "tiles32", "tiles16", "tile_count", "place"],
        source: routeSource, header: "using namespace metal;\n", ensureRowContiguous: true)

    static let tileColumns = 32

    /// Shared by the four kernels below.
    static let header = """
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        // The present kernel's gate: exp in FP32, each result rounded to bf16.
        inline bfloat accel_front_sigmoid(bfloat x) {
          const bfloat e = bfloat(metal::precise::exp(metal::abs(float(x)))); const bfloat y = bfloat(1) / (bfloat(1) + e);
          return (x < bfloat(0)) ? y : bfloat(1) - y;
        }
        // The size of v's leading bit, and v rounded up to bf16 (v >= 0).
        #define LSB(v) (isinf(v) ? INFINITY : as_type<float>((as_type<uint>(v) >> 23) << 23))
        #define UP16(v) as_type<bfloat>(ushort((as_type<uint>(v) + 0xffffu) >> 16))

        """

    static let columnsSource = """
        // Load only: per output row and 64-column group, scale, bias and code sum (coef), and what the allowance needs (caps):
        // the norm of s c + b, the norm of s c, the larger of |b| and |b + 8 s|. c = 0 .. 15, the codes as stored.
        const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, e = thread_position_in_grid.z, row = e * 1024u + n;
        uint s1 = 0u, s2 = 0u;
        for (uint i = 0; i < 8u; ++i) {
          const uint v = w_r[row * 256u + g * 8u + i];
          const uint4 a = (uint4(v) >> uint4(0, 4, 8, 12)) & 15u, b = (uint4(v) >> uint4(16, 20, 24, 28)) & 15u;
          s1 += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
          const uint4 q = a * a + b * b; s2 += q.x + q.y + q.z + q.w;
        }
        const bfloat s0 = s_r[row * 32u + g], b0 = b_r[row * 32u + g];
        const float s = float(s0), b = float(b0), shifted = fma(s, 8.0f, b);
        const float own = s * s * float(s2), cross = 2.0f * s * b * float(s1), flat = 64.0f * b * b;
        const float whole = max(own + cross + flat, 0.0f) + 0x1p-20f * (own + abs(cross) + flat);
        const uint at = ((e * 32u + (n >> 5u)) * 32u + g) * 96u + ((n & 28u) * 3u) + (n & 3u);
        coef[at] = as_type<ushort>(s0); coef[at + 4u] = as_type<ushort>(b0); coef[at + 8u] = ushort(s1);
        const float grow = 1.0f + 0x1p-20f;
        const float norm = sqrt(whole) * grow, codes = sqrt(own) * grow, level = max(abs(b), abs(shifted) * grow);
        caps[row * 96u + g] = UP16(norm); caps[row * 96u + 32u + g] = UP16(codes); caps[row * 96u + 64u + g] = UP16(level);
        """
    private static func columns(_ a: [MLXArray]) -> [MLXArray] {
        MLXFast.metalKernel(
            name: "qwen4_accel_front_columns", inputNames: ["w_r", "s_r", "b_r"], outputNames: ["coef", "caps"],
            source: columnsSource, header: header, ensureRowContiguous: true
        )(a, grid: (32, 1024, 256), threadGroup: (32, 1, 1), outputShapes: [[256 * 32 * 32 * 96], [256 * 1024 * 96]],
            outputDTypes: [.uint16, .bfloat16])
    }

    static let rowsSource = """
        // One token per threadgroup, 16 columns per lane: a lane holds what one lane of the present kernel adds in one of its four steps.
        // Written once per routed slot of this token that sits on a tile, at the slot's place in expert order.
        const uint m = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup, step = simdgroup_index_in_threadgroup;
        const uint col = step * 512u + lane * 16u, g = step * 8u + (lane >> 2u);
        float4 v[4], r[4]; uchar4 bytes[4];
        float gm = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          v[h] = float4(((const device bfloat4*)(x + m * 2048u + col))[h]);
          const float4 a = abs(v[h]); gm = max(gm, max(max(a.x, a.y), max(a.z, a.w)));
        }
        gm = max(gm, simd_shuffle_xor(gm, 1)); gm = max(gm, simd_shuffle_xor(gm, 2));
        const int ex = int(as_type<uint>(gm) >> 23) - 127;
        const bool usable = gm == 0.0f || (ex > -40 && ex < 60), some = usable && gm != 0.0f;
        const float up = some ? as_type<float>(uint(6 - ex + 127) << 23) : 0.0f, unit = some ? as_type<float>(uint(ex - 6 + 127) << 23) : 0.0f;
        // x = unit * byte + rest, exactly: rest is a multiple of x's last bit, at most 2^7 of them. The byte is stored plus 128.
        int whole = 0; float over = 0.0f, rmass = 0.0f, rsq = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          const float4 f = min(rint(v[h] * up), 127.0f); const int4 i = int4(f);
          bytes[h] = uchar4(i + 128); whole += i.x + i.y + i.z + i.w;
          r[h] = v[h] - f * unit;
          const float4 ar = abs(r[h]);
          over += r[h].x; over += r[h].y; over += r[h].z; over += r[h].w; rmass += (ar.x + ar.y) + (ar.z + ar.w); rsq += dot(r[h], r[h]);
        }
        // The present kernel's own rounding, in units of 2^-24. Sums of x c, c <= 15, are exact as long as they fit 24 bits above the lowest
        // bit in use. It adds four products, then the fours: only the sums that may not fit are counted, by norm (pre) and by sum of x (walk).
        #define FITS(mass, low) ((mass) == 0.0f || ((mass) * 16.5f < LSB(low) * 131072.0f && (low) > 0x1p-100f))
        float pre = 0.0f, walk = 0.0f, part = 0.0f, sq = 0.0f, s = 0.0f, mass = 0.0f, low = INFINITY;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 4u; ++h) {
          const float4 a = v[h], q = abs(a), l4 = select(q, float4(INFINITY), q == 0.0f);
          const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w;
          const float n2 = a.x * a.x + a.y * a.y, n3 = n2 + a.z * a.z, n4 = n3 + a.w * a.w;
          const float bm = q.x + q.y + q.z + q.w, bl = min(min(l4.x, l4.y), min(l4.z, l4.w));
          if (!FITS(bm, bl)) { pre += sqrt(n2) + sqrt(n3) + sqrt(n4); walk += abs(s2) + abs(s3) + abs(s4); }
          part += abs(s2) + abs(s3) + abs(s4);
          sq += n4; mass += bm; low = min(low, bl); s += s4;   // s: the present kernel's 16-column sum, in its order
          if (h > 0u) part += abs(s);
          if (h > 0u && !FITS(mass, low)) { pre += sqrt(sq); walk += abs(s); }
        }
        // Per term of a lane: its product with the scale and the addition of the bias part (2), the steps it is carried through, one level of the
        // closing tree. The other four levels add sums of whole groups and are counted by the product, from the sums it finds.
        float ao = fma(sqrt(sq), float(4u - max(step, 1u) + 3u), pre); ao *= ao;
        float along = abs(s), total = s;
        #define RED4(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
        #define LOW4(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2));
        RED4(ao) RED4(total) RED4(along) RED4(walk) RED4(part) RED4(mass) RED4(over) RED4(rmass) RED4(rsq) LOW4(low)
        whole += simd_shuffle_xor(whole, 1); whole += simd_shuffle_xor(whole, 2);
        const bool exact = mass == 0.0f || (mass * 1.01f < LSB(low) * 131072.0f && low > 0x1p-100f);   // then every sum of x and of rest above is exact
        const float grow = 1.0f + 0x1p-10f;
        // 253: 63 is what 64 FP32 additions can lose in any order; four times that is carried for the matrix units, and 1 for taking 8 sum(rest) off.
        const float weight = usable ? sqrt(ao) * grow : INFINITY, left = rmass == 0.0f ? 0.0f : 253.0f * (sqrt(rsq) + 0x1p-58f) * grow;
        // Where they are not: b meets the present kernel's own lane sums, added over the lanes (2 along); 8 s, at most twice max(|b|, |b + 8 s|),
        // meets what those sums (part), their addition (2 along) and the sum of rest (16 and 2 additions) lose.
        const float flat = usable ? (3.0f * abs(total) + 2.0f * along + walk + 2.0f * rmass + 0x1p-10f * mass + (exact ? 0.0f : 2.0f * part + 6.0f * along + 36.0f * rmass)) * grow : INFINITY;
        const uint4 row = uint4(as_type<uint>(usable ? total : NAN), as_type<uint>(unit), as_type<uint>(-8.0f * over), uint(8 * whole));   // NAN: the row goes to the finish
        for (uint k = 0; k < 8u; ++k) {
          const uint pl = place[m * 8u + k];
          if ((pl >> 31) == 0u) continue;
          const uint q = pl & 0xffffu;
          _Pragma("clang loop unroll(full)")
          for (uint h = 0; h < 4u; ++h) {
            ((device uchar4*)(top + q * 2048u + col))[h] = bytes[h];
            ((device bfloat4*)(rest + q * 2048u + col))[h] = bfloat4(r[h]);
          }
          if ((lane & 3u) == 0u) {
            ((device uint4*)grp)[q * 32u + g] = row;
            lim[q * 96u + g] = UP16(usable ? weight : 0.0f); lim[q * 96u + 32u + g] = UP16(usable ? left : 0.0f); lim[q * 96u + 64u + g] = UP16(usable ? flat : 0.0f);
          }
        }
        """
    private static let rowsKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_rows", inputNames: ["x", "place"], outputNames: ["top", "rest", "grp", "lim"],
        source: rowsSource, header: header, ensureRowContiguous: true)

    static let tileSource = """
        // One expert's rows against NT of its outputs. t = s sum x (c - 8) + (b + 8 s) sum x over 64 columns:
        //   sum x (c - 8) = unit * (sum (byte + 128) c - 128 sum c - 8 sum byte) + (sum rest c - 8 sum rest),
        // where the first bracket is whole numbers throughout. Rows past the tile's own count belong to the next expert: read, never written.
        const uint tile = threadgroup_position_in_grid.x, n0 = threadgroup_position_in_grid.y * uint(NT);
        if (tile >= tile_count[MT == 32 ? 0 : 1]) return;
        const uint e = tiles[2u * tile] & 255u, q0 = tiles[2u * tile + 1u] & 0xffffu, own = tiles[2u * tile + 1u] >> 16;
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> H(const_cast<device uint8_t*>(top) + q0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> L(const_cast<device bfloat*>(rest) + q0 * uint(K), dextents<int32_t, 2>(K, MT));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> Y((device uchar*)const_cast<device uint*>(w_r + (e * 1024u + n0) * 256u), dextents<int32_t, 2>(K, NT));
        constexpr auto desc = matmul2d_descriptor(MT, NT, 64, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<SG>> op;
        auto h0 = H.template slice<64, MT>(0, 0); auto l0 = L.template slice<64, MT>(0, 0); auto y0 = Y.template slice<64, NT>(0, 0);
        auto ih = op.template get_destination_cooperative_tensor<decltype(h0), decltype(y0), int32_t>();
        auto il = op.template get_destination_cooperative_tensor<decltype(l0), decltype(y0), float>();
        constexpr uint C = uint(MT * NT) / uint(32 * SG);
        #define HOLDS(T, i) (uint(i) < uint(T.get_capacity()) && T.is_valid_element(uint16_t(i)))
        #define PLACED(T, i, m, n) (HOLDS(T, i) && uint(T.get_multidimensional_index(uint16_t(i))[0]) == uint(n) && uint(T.get_multidimensional_index(uint16_t(i))[1]) == uint(m))
        #define REOPEN(i) { const auto to = ih.get_multidimensional_index(uint16_t(i)); if (uint(to[1]) < own) mask[(q0 + uint(to[1])) * 256u + ((n0 + uint(to[0])) >> 2u)] = 15u; }
        float4 tot[C / 4], run[C / 4]; ushort mi[C / 4], ni[C / 4]; bool fits[C / 4];
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 4; ++c) {
          const auto at = ih.get_multidimensional_index(uint16_t(4 * c)); tot[c] = 0; run[c] = 0; ni[c] = ushort(at[0]); mi[c] = ushort(at[1]);
          bool ok = (ni[c] & 3u) == 0u;
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < 4; ++j) ok = ok && PLACED(ih, 4 * c + j, mi[c], ni[c] + j) && PLACED(il, 4 * c + j, mi[c], ni[c] + j);
          fits[c] = ok;
        }
        _Pragma("clang loop unroll(disable)")
        for (int g = 0; g < K / 64; ++g) {
          auto hs = H.template slice<64, MT>(g * 64, 0); auto ls = L.template slice<64, MT>(g * 64, 0); auto ys = Y.template slice<64, NT>(g * 64, 0);
          op.run(hs, ys, ih);
          op.run(ls, ys, il);
          _Pragma("clang loop unroll(full)")
          for (uint16_t c = 0; c < C / 4; ++c) {
            const uint n = n0 + ni[c], at = ((e * 32u + (n >> 5u)) * 32u + uint(g)) * 96u + ((n & 28u) * 3u);
            const float4 sv = float4(*(const device bfloat4*)(coef + at)), bv = float4(*(const device bfloat4*)(coef + at + 4u));
            const int4 cs = int4(*(const device ushort4*)(coef + at + 8u));
            const uint4 gx = ((const device uint4*)grp)[(q0 + mi[c]) * 32u + uint(g)];
            const int4 hi = int4(ih[4 * c], ih[4 * c + 1], ih[4 * c + 2], ih[4 * c + 3]) - cs * 128 - int(gx.w);
            const float4 lo = float4(il[4 * c], il[4 * c + 1], il[4 * c + 2], il[4 * c + 3]) + as_type<float>(gx.z);
            const float4 dg = fma(float4(hi), as_type<float>(gx.y), lo);
            const float4 t = fma(dg, sv, as_type<float>(gx.x) * fma(sv, 8.0f, bv));
            tot[c] += t;
            run[c] += fma(abs(t), 6.0f, abs(tot[c]));
          }
        }
        // The rest of the allowance: sum over the groups of row factor * column factor, all non-negative and rounded up; the 2^-6 covers its own rounding.
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> P(const_cast<device bfloat*>(lim) + q0 * 96u, dextents<int32_t, 2>(96, MT));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Z(const_cast<device bfloat*>(caps) + (e * 1024u + n0) * 96u, dextents<int32_t, 2>(96, NT));
        constexpr auto small = matmul2d_descriptor(MT, NT, 96, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<small, execution_simdgroups<SG>> bop;
        auto ps = P.template slice<96, MT>(0, 0); auto zs = Z.template slice<96, NT>(0, 0);
        auto ib = bop.template get_destination_cooperative_tensor<decltype(ps), decltype(zs), float>();
        bop.run(ps, zs, ib);
        _Pragma("clang loop unroll(full)")
        for (uint16_t c = 0; c < C / 4; ++c) {
          bool ok = fits[c];
          _Pragma("clang loop unroll(full)")
          for (uint16_t j = 0; j < 4; ++j) ok = ok && PLACED(ib, 4 * c + j, mi[c], ni[c] + j);
          if (!ok) {
            for (uint16_t j = 0; j < 4; ++j) if (HOLDS(ih, 4 * c + j)) REOPEN(4 * c + j)
            continue;
          }
          if (uint(mi[c]) >= own) continue;
          const uint q = q0 + mi[c], n = n0 + ni[c];
          const float4 d = ((1.0f + 0x1p-6f) * 0x1p-24f) * (run[c] + abs(tot[c]) + float4(ib[4 * c], ib[4 * c + 1], ib[4 * c + 2], ib[4 * c + 3]));
          const bfloat4 a = bfloat4(tot[c] - d), b = bfloat4(tot[c] + d);
          *(device bfloat4*)(y1 + q * 1024u + n) = a;
          const bool4 same = a == b && isfinite(d) && isfinite(a) && abs(tot[c]) > 0x1p-60f;
          mask[q * 256u + (n >> 2u)] = uchar((same.x ? 0u : 1u) | (same.y ? 0u : 2u) | (same.z ? 0u : 4u) | (same.w ? 0u : 8u));
        }
        for (uint i = C; i < uint(ih.get_capacity()); ++i) if (HOLDS(ih, i)) REOPEN(i)
        """
    private static let tileKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_tile", inputNames: ["top", "rest", "grp", "lim", "w_r", "coef", "caps", "tiles", "tile_count"],
        outputNames: ["y1", "mask"], source: tileSource, header: header, ensureRowContiguous: true)

    static let finishSource = """
        // One routed slot, 4 contiguous blocks of 32 outputs (128 of its 512 outputs).
        // Packet slots copy 4 blocks; tile slots load `xs` and `sums` at most ONCE across all 4 blocks if any bit is open.
        const uint slot = threadgroup_position_in_grid.y, group = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
        const uint pl = place[slot], base_blk = group * 4u, out0 = slot * 512u + base_blk * 32u + lane;
        if ((pl >> 31) == 0u) {
          _Pragma("clang loop unroll(full)")
          for (uint p = 0u; p < 4u; ++p) y[out0 + p * 32u] = yr[out0 + p * 32u];
          return;
        }
        const uint q = pl & 0xffffu, ebase = ((pl >> 16) & 255u) * 1024u + base_blk * 32u;
        const bool small = ((pl >> 30) & 1u) != 0u;
        const device bfloat* y1 = small ? y16 : y32;
        const device uint8_t* mk = small ? m16 : m32;
        const uint at0 = q * 1024u + base_blk * 32u + lane, bytes0 = q * 256u + base_blk * 8u + lane;
        bfloat val0[4], val1[4];
        uint open0[4], open1[4];
        uint any_open = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0u; p < 4u; ++p) {
          val0[p] = y1[at0 + p * 32u];
          val1[p] = y1[at0 + p * 32u + 512u];
          open0[p] = simd_or(lane < 8u ? uint(mk[bytes0 + p * 8u]) << (lane * 4u) : 0u);
          open1[p] = simd_or(lane < 8u ? uint(mk[bytes0 + p * 8u + 128u]) << (lane * 4u) : 0u);
          any_open |= open0[p] | open1[p];
        }
        if (any_open != 0u) {
          const uint token = slot >> 3u;
          bfloat4 xv[16]; float sum[4];
          _Pragma("clang loop unroll(full)")
          for (uint k = 0; k < 4u; ++k) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 4u; ++h) xv[k * 4u + h] = ((const device bfloat4*)(xs + token * 2048u + k * 512u + lane * 16u))[h];
            sum[k] = sums[token * 128u + k * 32u + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (uint p = 0u; p < 4u; ++p) {
            const uint first = ebase + p * 32u;
            uint bits0 = open0[p];
            while (bits0 != 0u) {
              const uint i = ctz(bits0); bits0 &= bits0 - 1u;
              const uint n = first + i;
              float acc = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint k = 0; k < 4u; ++k) {
                const uint2 pw = *(const device uint2*)(w_r + n * 256u + k * 64u + lane * 2u);
                float fours = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < 2u; ++j) {
                  const uint4 lo = uint4(pw[j]) & uint4(0xfu, 0xf0u, 0xf00u, 0xf000u), hi = uint4(pw[j] >> 16) & uint4(0xfu, 0xf0u, 0xf00u, 0xf000u);
                  const float4 c0 = float4(lo), c1 = float4(hi), x0 = float4(xv[k * 4u + j * 2u]), x1 = float4(xv[k * 4u + j * 2u + 1u]);
                  fours += (x0.x * c0.x + x0.y * c0.y + x0.z * c0.z + x0.w * c0.w);
                  fours += (x1.x * c1.x + x1.y * c1.y + x1.z * c1.z + x1.w * c1.w);
                }
                const float sc = float(s_r[n * 32u + k * 8u + (lane >> 2u)]), bi = float(b_r[n * 32u + k * 8u + (lane >> 2u)]);
                acc += sc * fours + sum[k] * bi;
              }
              acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 4);
              acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 16);
              if (lane == i) val0[p] = bfloat(acc);
            }
            uint bits1 = open1[p];
            while (bits1 != 0u) {
              const uint i = ctz(bits1); bits1 &= bits1 - 1u;
              const uint n = first + 512u + i;
              float acc = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint k = 0; k < 4u; ++k) {
                const uint2 pw = *(const device uint2*)(w_r + n * 256u + k * 64u + lane * 2u);
                float fours = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < 2u; ++j) {
                  const uint4 lo = uint4(pw[j]) & uint4(0xfu, 0xf0u, 0xf00u, 0xf000u), hi = uint4(pw[j] >> 16) & uint4(0xfu, 0xf0u, 0xf00u, 0xf000u);
                  const float4 c0 = float4(lo), c1 = float4(hi), x0 = float4(xv[k * 4u + j * 2u]), x1 = float4(xv[k * 4u + j * 2u + 1u]);
                  fours += (x0.x * c0.x + x0.y * c0.y + x0.z * c0.z + x0.w * c0.w);
                  fours += (x1.x * c1.x + x1.y * c1.y + x1.z * c1.z + x1.w * c1.w);
                }
                const float sc = float(s_r[n * 32u + k * 8u + (lane >> 2u)]), bi = float(b_r[n * 32u + k * 8u + (lane >> 2u)]);
                acc += sc * fours + sum[k] * bi;
              }
              acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 4);
              acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 16);
              if (lane == i) val1[p] = bfloat(acc);
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (uint p = 0u; p < 4u; ++p) {
          const bfloat a = val0[p], b = val1[p];
          const bfloat sv = accel_front_sigmoid(a);
          const bfloat v = a * sv;
          y[out0 + p * 32u] = v * b;
        }
        """
    private static let finishKernel = MLXFast.metalKernel(
        name: "qwen4_accel_front_finish",
        inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "place", "yr", "y16", "m16", "y32", "m32"], outputNames: ["y"],
        source: finishSource, header: header, ensureRowContiguous: true)
}
