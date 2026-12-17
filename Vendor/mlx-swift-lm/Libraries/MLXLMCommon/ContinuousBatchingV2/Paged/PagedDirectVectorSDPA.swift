// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Zero-copy fused write + direct paged exact-vector SDPA + fused output gate
// for single-stream dense Qwen4 full-attention decode and MTP verify windows.
//
// Replaces the 6-launch chain (contiguous values copy, segment KV write,
// covering range gather, segment completion witness, contiguous sdpa_vector,
// and transpose + sigmoidGate) with ONE Metal launch that:
//   1. Performs the single-writer in-place K/V write of the window's L tokens
//      into the single KV segment (race-free: all threadgroups read the newest
//      L tokens from the input K/V tensors directly, never from the freshly
//      written segment slots, and chain `group.writeFence`).
//   2. Reads historical K/V directly from the paged segment using 128-bit
//      `uint4` loads and shift/mask page addressing (`i >> 4`, `i & 15`,
//      `page - bound0`), eliminating the whole-history gather copy and
//      temporary buffer allocation.
//   3. Preserves MLX's `sdpa_vector` one-pass arithmetic expression for
//      expression (`BN = 32` strided key striping, `fast::exp`, `simd_max`,
//      `simd_sum`, `precise::divide`, exact causal bound), while amortizing
//      K/V loads across `HPT = 2` query heads per threadgroup for `L >= 3`
//      and using a 4-bank reduction buffer to cut threadgroup barriers 4x.
//   4. Applies exact `Sigmoid` gating (`out * sigmoid(gate)`) directly in the
//      store epilogue, writing contiguous `[1, L, HQ * D]` output ready for
//      `o_proj`.
//
// Kill switch: `DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA=0` (also `false/no/off`)
// restores the existing `qwen4AttendDense` + `sigmoidGate` path.
//
// `QSA_SDPA_FAST` (PR #136's `fastVerifyKernel`): verify windows of 2 to 4
// rows read the page table, gate and newest key before the key loop, issue
// `UNR` keys' loads before their scores, transpose partial outputs through a
// padded buffer and finish the 32-way sums with `simd_sum`'s butterfly. Same
// operations, same order. Served per width only after a load-time bit check
// against the served verify launch and a fence-chained `< 0.98` race. K1
// builds on it (UNR 1) once the bit check passes. Kill:
// `DARKBLOOM_QWEN4_QSA_SDPA_FAST=0`; K1 back on the tail kernel:
// `DARKBLOOM_QWEN4_QSA_QK_PROLOGUE_FAST=0`.

import Foundation
import MLX
import MLXFast

enum PagedDirectVectorSDPA {
    static let environmentKey = "DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA"
    static let headDim = 256
    static let pageSize = 16
    static let maximumKeys = PagedCausalVectorVerify.maximumKeys

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabled }

    /// Direct verify can use the current table for both reads and reserved
    /// writes, and publish the next RoPE offset alongside the write fence.
    private static let verifyPlanEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAGED_VERIFY_PLAN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let dtype: DType
        let kvH: Int
        let qH: Int
        let qL: Int
        let verifyPlan: Bool
        let fast: Bool
    }

    static let fastEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_SDPA_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// The dtype whose bit check passed, and the widths whose race the fast
    /// launch won: written only by `CBv2QSASDPAFast.enable` at load.
    nonisolated(unsafe) static var fastWidths: Set<Int> = []
    nonisolated(unsafe) static var fastDType: DType?

    /// K1 builds on the fast launch (UNR 1) once its bit check passed.
    /// `DARKBLOOM_QWEN4_QSA_QK_PROLOGUE_FAST=0` keeps K1 on the tail kernel.
    static let prologueFastEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_QK_PROLOGUE_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// The fast launch addresses a page's rows with 32-bit offsets.
    static let fastMaximumPages: Int32 = 1 << 18

    static func fastServes(width: Int, dtype: DType) -> Bool {
        fastEnabled && fastDType == dtype && fastWidths.contains(width)
    }

    /// Query heads per threadgroup and keys per load batch of the fast launch.
    static func fastShape(width: Int) -> (hpt: Int, unr: Int) {
        width >= 3 ? (2, 2) : (1, 1)
    }

    private static let launchCacheLimit = 64
    private static let scalarCacheLimit = 32
    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var scaleCache: [UInt32: MLXArray] = [:]
    nonisolated(unsafe) private static var vbaseCache: [Int: MLXArray] = [:]
    // The allocator can alternate segments between layers. Keep the latest
    // immutable four integers per segment base, never a row, table or fence.
    nonisolated(unsafe) private static var windows:
        [Int32: (frontier: Int, width: Int, meta: MLXArray)] = [:]

    private static func windowMeta(frontier: Int, width: Int, bound: Int32) -> MLXArray {
        cacheLock.withLock {
            let last = windows[bound]
            if let last, last.frontier == frontier, last.width == width {
                return last.meta
            }
            let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), bound])
            if last != nil || windows.count < scalarCacheLimit {
                windows[bound] = (frontier, width, meta)
            }
            return meta
        }
    }

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        cacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    private static func cachedScale(_ scale: Float) -> MLXArray {
        let key = scale.bitPattern
        return cacheLock.withLock {
            if let cached = scaleCache[key] { return cached }
            let array = MLXArray([scale])
            if scaleCache.count < scalarCacheLimit {
                scaleCache[key] = array
            }
            return array
        }
    }

    private static func cachedVBase(_ valueOffset: Int) -> MLXArray {
        cacheLock.withLock {
            if let cached = vbaseCache[valueOffset] { return cached }
            let array = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
            if vbaseCache.count < scalarCacheLimit {
                vbaseCache[valueOffset] = array
            }
            return array
        }
    }

    /// Fused write + direct paged exact-vector SDPA + sigmoid output gate for
    /// a single-segment, unquantized, windowless, `baseOffset == 0` row.
    ///
    /// - Parameters:
    ///   - queries: `[1, HQ, L, 256]` rotated queries (`bfloat16` or `float16`).
    ///   - keys: `[1, KVH, L, 256]` rotated new keys (same dtype).
    ///   - values: `[1, KVH, L, 256]` new values (may be non-contiguous, same dtype).
    ///   - gate: `[1, L, HQ, 256]` output gate view (may be non-contiguous, same dtype).
    ///   - group: Owning segmented native `PagedKVGroup`.
    ///   - segment: The single `PagedKVSegment` holding every page in `plan.table`.
    ///   - plan: Cached page-table plan for `row` (already covering `0 ..< frontier + L`).
    ///   - pages: Host table of that same row after the reservation.
    ///   - offsets: The layer's pre-write device position snapshot.
    ///   - writeSlots: Physical slot indices `page * 16 + slot` reserved for `frontier ..< frontier + L`.
    ///   - frontier: Logical token count BEFORE writing these `L` tokens.
    ///   - scale: Attention scale (`headDim^-0.5`).
    ///   - rawQK: K1 (`CBv2QSAQKPrologue`): the raw q/k projection rows. When
    ///     K1 is verified for this width the launch normalizes and rotates
    ///     them itself (`queries` / `keys` are then never read); otherwise,
    ///     or if its launch cannot be built, the incumbent launch runs.
    /// - Returns: Gated output and, when fused, the advanced position. Nil
    ///   (without touching `group.writeFence`) if not eligible.
    static func writeAndAttendGated(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gate: MLXArray,
        group: PagedKVGroup,
        segment: PagedKVSegment,
        plan: PagedSelectedGather.Plan,
        pages: [Int32],
        offsets: MLXArray,
        writeSlots: [Int32],
        frontier: Int,
        scale: Float,
        rawQK: CBv2QSARawQK? = nil
    ) -> (output: MLXArray, nextOffsets: MLXArray?)? {
        guard isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            group.key.quantization == nil,
            !group.key.isAsymmetric,
            group.pageSize == pageSize,
            group.key.headDim == headDim,
            group.key.valueHeadDim == headDim,
            queries.ndim == 4, keys.ndim == 4, values.ndim == 4, gate.ndim == 4,
            queries.dim(0) == 1, keys.dim(0) == 1, values.dim(0) == 1,
            gate.dim(0) == 1,
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, group.dtype == queries.dtype
        else { return nil }

        let qH = queries.dim(1)
        let qL = queries.dim(2)
        let kvH = keys.dim(1)
        let totalKeys = frontier + qL
        guard (1 ... 8).contains(qL),
            writeSlots.count == qL,
            queries.dim(3) == headDim, keys.dim(2) == qL, keys.dim(3) == headDim,
            values.dim(1) == kvH, values.dim(2) == qL, values.dim(3) == headDim,
            gate.dim(1) == qL, gate.dim(2) == qH, gate.dim(3) == headDim,
            kvH > 0, qH % kvH == 0,
            frontier >= 0, totalKeys >= qL, totalKeys <= maximumKeys,
            plan.table.size * pageSize >= totalKeys
        else { return nil }

        let bound0 = Int32(segment.pages.lowerBound)
        let segPageCount = Int32(segment.pages.count)
        let verifyPlan = verifyPlanEnabled && (2 ... 4).contains(qL) && qH == 16 && kvH == 2
            && offsets.dtype == .int32 && offsets.ndim == 1 && offsets.dim(0) == 1
            && pages.count == plan.table.size
        var packedWriteSlots = [Int32](repeating: 0, count: verifyPlan ? 0 : max(8, qL * 2))
        for t in 0 ..< qL {
            let physical = writeSlots[t]
            let physPage = physical / Int32(pageSize)
            let localPage = physPage - bound0
            let slot = physical % Int32(pageSize)
            guard localPage > 0, localPage < segPageCount, slot >= 0, slot < Int32(pageSize)
            else { return nil }
            if verifyPlan {
                // The plan is keyed by this row's tableVersion. Check every
                // address against the slot granted by reserveNativeWriteSlots,
                // including a window crossing discontiguous physical pages.
                let position = frontier + t
                guard pages[position / pageSize] == physPage, position % pageSize == Int(slot)
                else { return nil }
            } else {
                packedWriteSlots[t * 2] = localPage
                packedWriteSlots[t * 2 + 1] = slot
            }
        }

        let pagesFit = segPageCount <= fastMaximumPages
        let fast = verifyPlan && pagesFit && fastServes(width: qL, dtype: queries.dtype)
        let meta = verifyPlan
            ? windowMeta(frontier: frontier, width: qL, bound: bound0)
            : MLXArray([Int32(totalKeys), Int32(frontier), Int32(qL), bound0, 0, 0, 0, 0])
        let vbase = cachedVBase(segment.valueOffset)
        let positionsOrSlots = verifyPlan ? offsets : MLXArray(packedWriteSlots)
        let scaleArray = cachedScale(scale)

        // K1: the q/k RMSNorm + rope in this launch's prologue, from the raw
        // rows. Nil (nothing built, nothing published) keeps the launch below.
        if let rawQK,
            let outputs = prologueOutputs(
                rawQK, values: values, gate: gate, storage: segment.storage, table: plan.table,
                offsets: offsets, meta: meta, vbase: vbase, previous: group.writeFence,
                scale: scaleArray, dtype: queries.dtype, qH: qH, kvH: kvH, qL: qL,
                addressed: (pagesFit || !prologueOnFast)
                    && (verifyPlan
                        || tableAddresses(
                            pages: pages, tableSize: plan.table.size, writeSlots: writeSlots,
                            frontier: frontier)))
        {
            group.writeFence = outputs[1]
            record(width: qL)
            recordPrologue()
            return (outputs[0], outputs[2])
        }
        let launch = incumbentLaunch(
            dtype: queries.dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: verifyPlan, fast: fast)
        // This only builds a lazy node. Decline before publishing the fence
        // if construction fails. Never retry a write after evaluation starts.
        guard let outputs = try? withError({
            launch([
                queries, keys, values, gate, segment.storage,
                plan.table, positionsOrSlots, meta, vbase,
                group.writeFence, scaleArray,
            ])
        }), outputs.count == (verifyPlan ? 3 : 2) else { return nil }

        group.writeFence = outputs[1]
        record(width: qL)
        return (outputs[0], verifyPlan ? outputs[2] : nil)
    }

    /// The incumbent window launch (`writeAndAttendGated`'s, moved here so
    /// K1's load-time check runs exactly what serving would). HPT is 1 or 2
    /// and DO_CAUSAL false or true (L = 1...8): three compiled variants, plus
    /// the fast launch (verify plan only) where `fast`.
    static func incumbentLaunch(
        dtype: DType, kvH: Int, qH: Int, qL: Int, verifyPlan: Bool, fast: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch {
        let gqa = qH / kvH
        let useFast = fast && verifyPlan
        let hpt = useFast ? fastShape(width: qL).hpt : (qL >= 3 && gqa % 2 == 0) ? 2 : 1
        let headGroups = qH / hpt
        let doCausal = qL > 1
        return cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: verifyPlan, fast: useFast)
        ) {
            let shape = [1, qL, qH * headDim]
            let verifying =
                (tailVerified ? tailKernel : nil) ?? (lanesVerified ? lanesKernel : nil) ?? verifyKernel
            var template: [(String, any KernelTemplateArg)] = [
                ("T", dtype),
                ("KVH", kvH),
                ("HQ", qH),
                ("GQA", gqa),
                ("HPT", hpt),
                ("DO_CAUSAL", doCausal),
            ]
            if useFast { template.append(("UNR", fastShape(width: qL).unr)) }
            return (useFast ? fastVerifyKernel : verifyPlan ? verifying : kernel).prepare(
                template: template,
                grid: (1024 * headGroups, qL, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: verifyPlan ? [shape, [1], [1]] : [shape, [1]],
                outputDTypes: verifyPlan ? [dtype, .int32, .int32] : [dtype, .int32])
        }
    }

    /// Every reserved slot is the one the host table addresses: K1 serves one
    /// token with the verify kernels' table addressing (`verifyPlan` checked
    /// this for two to four). Bounds-checked; false declines K1 only.
    private static func tableAddresses(
        pages: [Int32], tableSize: Int, writeSlots: [Int32], frontier: Int
    ) -> Bool {
        guard pages.count == tableSize else { return false }
        for (t, physical) in writeSlots.enumerated() {
            let position = frontier + t
            guard position >= 0, position / pageSize < pages.count,
                pages[position / pageSize] == physical / Int32(pageSize),
                position % pageSize == Int(physical % Int32(pageSize))
            else { return false }
        }
        return true
    }

    private static let kernelHeader = """
        struct PagedDirectSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };

        template <typename T>
        inline void paged_direct_load8_aligned(const device T* ptr, thread float* out) {
          for (int i = 0; i < 8; ++i) {
            out[i] = float(ptr[i]);
          }
        }

        template <>
        inline void paged_direct_load8_aligned<half>(const device half* ptr, thread float* out) {
          uint4 packed = *((const device uint4*)(ptr));
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<half>(a.x));
          out[1] = float(as_type<half>(a.y));
          out[2] = float(as_type<half>(b.x));
          out[3] = float(as_type<half>(b.y));
          out[4] = float(as_type<half>(c.x));
          out[5] = float(as_type<half>(c.y));
          out[6] = float(as_type<half>(d.x));
          out[7] = float(as_type<half>(d.y));
        }

        template <>
        inline void paged_direct_load8_aligned<bfloat16_t>(
            const device bfloat16_t* ptr, thread float* out) {
          uint4 packed = *((const device uint4*)(ptr));
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<bfloat16_t>(a.x));
          out[1] = float(as_type<bfloat16_t>(a.y));
          out[2] = float(as_type<bfloat16_t>(b.x));
          out[3] = float(as_type<bfloat16_t>(b.y));
          out[4] = float(as_type<bfloat16_t>(c.x));
          out[5] = float(as_type<bfloat16_t>(c.y));
          out[6] = float(as_type<bfloat16_t>(d.x));
          out[7] = float(as_type<bfloat16_t>(d.y));
        }

        template <typename T>
        inline void paged_direct_copy8_to_seg(
            device T* dst,
            const device T* src_base,
            int64_t base_off,
            int64_t step) {
          for (int i = 0; i < 8; ++i) {
            dst[i] = src_base[base_off + int64_t(i) * step];
          }
        }

        template <>
        inline void paged_direct_copy8_to_seg<half>(
            device half* dst,
            const device half* src_base,
            int64_t base_off,
            int64_t step) {
          ushort2 a = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(0) * step]),
              as_type<ushort>(src_base[base_off + int64_t(1) * step]));
          ushort2 b = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(2) * step]),
              as_type<ushort>(src_base[base_off + int64_t(3) * step]));
          ushort2 c = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(4) * step]),
              as_type<ushort>(src_base[base_off + int64_t(5) * step]));
          ushort2 d = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(6) * step]),
              as_type<ushort>(src_base[base_off + int64_t(7) * step]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }

        template <>
        inline void paged_direct_copy8_to_seg<bfloat16_t>(
            device bfloat16_t* dst,
            const device bfloat16_t* src_base,
            int64_t base_off,
            int64_t step) {
          ushort2 a = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(0) * step]),
              as_type<ushort>(src_base[base_off + int64_t(1) * step]));
          ushort2 b = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(2) * step]),
              as_type<ushort>(src_base[base_off + int64_t(3) * step]));
          ushort2 c = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(4) * step]),
              as_type<ushort>(src_base[base_off + int64_t(5) * step]));
          ushort2 d = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(6) * step]),
              as_type<ushort>(src_base[base_off + int64_t(7) * step]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "cbv2_paged_direct_sdpa_vector_gated",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "write_slots", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence"],
        source: kernelSource,
        header: kernelHeader,
        ensureRowContiguous: false,
        mutableInputs: ["segment"])

    private static let verifyKernel = MLXFast.metalKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: kernelSource,
        header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n",
        ensureRowContiguous: false,
        mutableInputs: ["segment"])

    /// `verifyKernel` with the end of every output tile spread over lanes: lane
    /// j < 8 divides, gates and writes value j, where lane 0 took all eight in
    /// turn. The same operations on the same values. Compared with
    /// `verifyKernel` at load (`preCheckLanes`); a difference or a failed
    /// launch keeps it. Kill: `DARKBLOOM_QWEN4_SDPA_GATE_LANES=0`.
    nonisolated(unsafe) private static var lanesVerified = false
    private static let lanesSource: String? = {
        func replacing(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let quotient = "total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);"
        guard let first = replacing(kernelSource, "out_vals[j] = " + quotient, "out_vals[j] = acc;"),
            let both = replacing(first, "out_vals[4 + j] = " + quotient, "out_vals[4 + j] = acc;"),
            let end = both.range(of: "if (simd_lid == 0) {\n    const int qh"),
            both.components(separatedBy: "if (simd_lid == 0) {\n    const int qh").count == 2
        else { return nil }
        return String(both[..<end.lowerBound]) + """
                float mine = out_vals[0];
                  _Pragma("clang loop unroll(full)")
                  for (int j = 1; j < 8; ++j) mine = simd_lid == uint(j) ? out_vals[j] : mine;
                  if (simd_lid < 8) {
                    const int qh = q_head_base + h;
                    const size_t o_base =
                        (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                    const int64_t gb =
                        int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                    PagedDirectSigmoid sig;
                    const T attn_val = static_cast<T>(
                        total_sum == 0.0f ? mine : metal::precise::divide(mine, total_sum));
                    const T g_val = gate[gb + int64_t(simd_lid) * g_s3];
                    out[o_base + size_t(simd_lid)] = attn_val * sig(g_val);
                  }
                }
                """
    }()
    private static let lanesKernel: MLXFast.MLXFastKernel? = {
        guard let lanesSource else { return nil }
        return MLXFast.metalKernel(
            name: "cbv2_paged_verify_sdpa_vector_gated_lanes",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: lanesSource,
            header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n",
            ensureRowContiguous: false,
            mutableInputs: ["segment"])
    }()

    /// `verifyKernel` with a shorter end. The page index of a SIMD group's next
    /// key is read one key ahead. The cross-SIMD-group reduction moves up to
    /// six value chunks through threadgroup memory per barrier (the four-bank
    /// buffer took one barrier per four; two heads: five barriers, not seven),
    /// and lane 8h + j finishes value j of head h (division, gate, product),
    /// so both heads' tails run at once. Every value's operations and order
    /// are unchanged. Bench (us a launch, 580 / 790 keys): 2 rows 14.18 ->
    /// 13.90 / 17.41 -> 17.13; 3 rows 18.34 -> 17.50 / 21.67 -> 20.75; 4 rows
    /// 18.35 -> 17.58 / 21.77 -> 20.86, all bits equal. Compared with
    /// `verifyKernel` at load (`preCheckTail`); a difference or a failed launch
    /// keeps the lanes or stock kernel. Kill: `DARKBLOOM_QWEN4_SDPA_TAIL=0`.
    nonisolated(unsafe) private static var tailVerified = false
    private static let tailSource: String? = {
        func replacing(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let marker = "// Cross-simdgroup"
        guard
            let declared = replacing(
                kernelSource,
                """
                threadgroup float outputs[4][BN * BD];
                threadgroup float max_scores[BN];
                threadgroup float sum_exp_scores[BN];
                """,
                """
                constexpr int CAP = 6;
                threadgroup float xch[CAP * BN * BD];
                threadgroup float xms[2 * HPT * BN];
                """),
            let paged = replacing(
                declared,
                """
                int i = int(simd_gid);
                for (; i < hist_limit; i += BN) {
                  const int page = table[i >> 4];
                """,
                """
                int i = int(simd_gid);
                int page_next = i < hist_limit ? table[i >> 4] : 0;
                for (; i < hist_limit; i += BN) {
                  const int page = page_next;
                  if (i + BN < hist_limit) page_next = table[(i + BN) >> 4];
                """),
            let end = paged.range(of: marker), paged.components(separatedBy: marker).count == 2
        else { return nil }
        return String(paged[..<end.lowerBound]) + """
                // Cross-simdgroup reduction: every head's eight value chunks go through
                // threadgroup memory CAP chunks at a time (sdpa_vector's order per value).
                const int64_t g_s1 = gate_strides[1];
                const int64_t g_s2 = gate_strides[2];
                const int64_t g_s3 = gate_strides[3];
                const int out_d0 = int(simd_gid) * 8;
                constexpr int CH = 8 * HPT;
                if (simd_lid == 0) {
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    xms[h * BN + int(simd_gid)] = max_score[h];
                    xms[(HPT + h) * BN + int(simd_gid)] = sum_exp_score[h];
                  }
                }
                float factor[HPT];
                float total_sum[HPT];
                float out_vals[HPT][8];
                _Pragma("clang loop unroll(full)")
                for (int c0 = 0; c0 < CH; c0 += CAP) {
                  if (c0 > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int c = 0; c < CAP; ++c) {
                    if (c0 + c < CH) {
                      xch[c * BN * BD + simd_lid * BD + simd_gid] = o[(c0 + c) / 8][(c0 + c) % 8];
                    }
                  }
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                  if (c0 == 0) {
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < HPT; ++h) {
                      float ms = xms[h * BN + int(simd_lid)];
                      float new_max = simd_max(ms);
                      factor[h] = metal::fast::exp(ms - new_max);
                      total_sum[h] = simd_sum(xms[(HPT + h) * BN + int(simd_lid)] * factor[h]);
                    }
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int c = 0; c < CAP; ++c) {
                    if (c0 + c < CH) {
                      out_vals[(c0 + c) / 8][(c0 + c) % 8] =
                          simd_sum(xch[c * BN * BD + simd_gid * BD + simd_lid] * factor[(c0 + c) / 8]);
                    }
                  }
                }
                // Lane 8h + j finishes value j of head h: its division, gate and product.
                float mine = out_vals[0][0];
                float mine_sum = total_sum[0];
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    if (h + j > 0 && simd_lid == uint(8 * h + j)) {
                      mine = out_vals[h][j];
                      mine_sum = total_sum[h];
                    }
                  }
                }
                if (simd_lid < uint(8 * HPT)) {
                  const int h = int(simd_lid) / 8;
                  const int j = int(simd_lid) % 8;
                  const int qh = q_head_base + h;
                  const size_t o_base =
                      (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                  const int64_t gb =
                      int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                  PagedDirectSigmoid sig;
                  const T attn_val = static_cast<T>(
                      mine_sum == 0.0f ? mine : metal::precise::divide(mine, mine_sum));
                  const T g_val = gate[gb + int64_t(j) * g_s3];
                  out[o_base + size_t(j)] = attn_val * sig(g_val);
                }

                """
    }()
    private static let tailKernel: MLXFast.MLXFastKernel? = {
        guard let tailSource else { return nil }
        return MLXFast.metalKernel(
            name: "cbv2_paged_verify_sdpa_vector_gated_tail",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: tailSource,
            header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n",
            ensureRowContiguous: false,
            mutableInputs: ["segment"])
    }()

    /// The tail kernel against `verifyKernel` (`preCheckLanes`' windows).
    static func preCheckTail() throws -> Int? {
        tailVerified = false
        guard let tail = tailKernel else { return nil }
        let differing = try differingFromVerify(tail)
        tailVerified = differing == 0
        return differing
    }

    /// Both kernels on random windows of two to four tokens at two history
    /// lengths, every output word. Returns the differing values; nil: not run.
    static func preCheckLanes() throws -> Int? {
        lanesVerified = false
        guard let lanes = lanesKernel else { return nil }
        let differing = try differingFromVerify(lanes)
        lanesVerified = differing == 0
        return differing
    }

    /// `candidate` against `verifyKernel`: differing output values.
    private static func differingFromVerify(_ lanes: MLXFast.MLXFastKernel) throws -> Int {
        let (heads, kvHeads, pages) = (16, 2, 48)
        let half = pages * kvHeads * pageSize * headDim
        func random(_ shape: [Int], _ seed: Int, _ scale: Float) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed))) * scale).asType(.bfloat16)
        }
        var differing = 0
        for width in 2 ... 4 {
            for frontier in [509, 630] {
                let seed = 8_000 + width * 100 + frontier
                let queries = random([1, heads, width, headDim], seed, 1)
                let keys = random([1, kvHeads, width, headDim], seed + 1, 1)
                let values = random([1, kvHeads, width, headDim], seed + 2, 1)
                let gate = random([1, width, heads, headDim], seed + 3, 3)
                let table = MLXArray((0 ..< 41).map { Int32(1 + ($0 * 7) % 41) })
                let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), 0])
                let perTile = width >= 3 ? 2 : 1
                let shape = [1, width, heads * headDim]
                func run(_ kernel: MLXFast.MLXFastKernel) -> MLXArray {
                    let storage = random([2 * half], seed + 4, 1)
                    return kernel(
                        [
                            queries, keys, values, gate, storage, table, MLXArray([Int32(frontier)]),
                            meta, cachedVBase(half), MLXArray([Int32(0)]), cachedScale(0.0625),
                        ],
                        template: [
                            ("T", DType.bfloat16), ("KVH", kvHeads), ("HQ", heads),
                            ("GQA", heads / kvHeads), ("HPT", perTile), ("DO_CAUSAL", true),
                        ],
                        grid: (1024 * heads / perTile, width, 1), threadGroup: (1024, 1, 1),
                        outputShapes: [shape, [1], [1]], outputDTypes: [.bfloat16, .int32, .int32])[0]
                }
                let (stock, spread) = (run(verifyKernel), run(lanes))
                eval(stock, spread)
                differing += notEqual(stock.view(dtype: .uint16), spread.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
            }
        }
        return differing
    }

    private static let fastHeader = kernelHeader + """

        template <typename T>
        inline void paged_direct_unpack8(uint4 packed, thread float* out) {
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<T>(a.x));
          out[1] = float(as_type<T>(a.y));
          out[2] = float(as_type<T>(b.x));
          out[3] = float(as_type<T>(b.y));
          out[4] = float(as_type<T>(c.x));
          out[5] = float(as_type<T>(c.y));
          out[6] = float(as_type<T>(d.x));
          out[7] = float(as_type<T>(d.y));
        }
        """

    private static let fastVerifyKernel = MLXFast.metalKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_fast",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource,
        header: fastHeader,
        ensureRowContiguous: false,
        mutableInputs: ["segment"])

    private static let fastKernelSource = """
            constexpr int BN = 32;
            constexpr int BD = 32;
            constexpr int D = 256;
            constexpr int S = 16;

            constexpr int BDP = BD + 1;
            constexpr int RB = 6;
            threadgroup float outputs[RB][BN * BDP];
            threadgroup float max_scores[HPT][BN];
            threadgroup float sum_exp_scores[HPT][BN];

            const int hg_idx = int(threadgroup_position_in_grid.x);
            const int q_seq_idx = int(threadgroup_position_in_grid.y);
            const uint lin = thread_index_in_threadgroup;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;

            // Lane l holds the page of this simdgroup's key iteration l (bounded by the
            // table's own length, so this read does not wait for meta).
            const int pk = int(simdgroup_index_in_threadgroup) + 32 * int(thread_index_in_simdgroup);
            const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
            const int N = meta[0];
            const int frontier = meta[1];
            const int qL = meta[2];
            const int bound0 = meta[3];
            const size_t v_offset = size_t(vbase[0]);

            // Fused single-writer in-place KV write, as in the verify launch.
            if (hg_idx == 0 && q_seq_idx == 0) {
              const int total_vecs = KVH * qL * 32;
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < total_vecs; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int row_t = vidx >> 5;
                const int wh = row_t / qL;
                const int wt = row_t % qL;
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t k_base =
                    int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3;
                const int64_t v_base =
                    int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (lin == 0) {
                fence[0] = previous[0] + 1;
                next_offsets[0] = offsets[0] + qL;
              }
            }

            const int q_head_base = hg_idx * HPT;
            const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
            const int hist_limit = min(frontier, limit);
            const int my_page = page_raw - bound0;
            const int jl = int(simd_lid & 7u);
            T g_pre[HPT];
            {
              const int64_t g_s1 = gate_strides[1];
              const int64_t g_s2 = gate_strides[2];
              const int64_t g_s3 = gate_strides[3];
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                const int64_t gb = int64_t(q_seq_idx) * g_s1 + int64_t(q_head_base + h) * g_s2
                    + int64_t(int(simd_gid) * 8 + jl) * g_s3;
                g_pre[h] = gate[gb];
              }
            }
            const int kv_head_idx = q_head_base / GQA;
            const int d0 = int(simd_lid) * 8;
            const float q_scale = scale[0];

            float qv[HPT][8];
            float o[HPT][8];
            float max_score[HPT];
            float sum_exp_score[HPT];

            const int64_t q_s1 = q_strides[1];
            const int64_t q_s2 = q_strides[2];
            const int64_t q_s3 = q_strides[3];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const int qh = q_head_base + h;
              const int64_t qb =
                  int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }

            float kv[8];
            float vv[8];
            // This simdgroup's key among the newest tokens [frontier, limit), if any, read
            // before the history loop.
            const int i_new = frontier + ((int(simd_gid) - frontier) % BN + BN) % BN;
            float kn[8];
            float vn[8];
            if (i_new < limit) {
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              const int local_t = i_new - frontier;
              const int64_t kb =
                  int64_t(kv_head_idx) * k_s1 + int64_t(local_t) * k_s2 + int64_t(d0) * k_s3;
              const int64_t vb =
                  int64_t(kv_head_idx) * v_s1 + int64_t(local_t) * v_s2 + int64_t(d0) * v_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                kn[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
                vn[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
              }
            }
            // Page p, slot s of this kv head and lane: kbase + p * KVH * S * D + s * D.
            const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
            const device T* vbase_p = kbase + v_offset;

            // Pass 1: historical keys [0, hist_limit) from the paged segment, UNR keys'
            // loads issued before their scores and updates.
            int i = int(simd_gid);
            {
              int it = 0;
              for (; i + BN * (UNR - 1) < hist_limit; i += BN * UNR, it += UNR) {
                uint4 kp[UNR];
                uint4 vp[UNR];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  const int ii = i + BN * u;
                  const int lp = simd_shuffle(my_page, ushort(it + u));
                  const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(ii & 15) * uint(D));
                  kp[u] = *((const device uint4*)(kbase + src));
                  vp[u] = *((const device uint4*)(vbase_p + src));
                }
                float sc[UNR][HPT];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  paged_direct_unpack8<T>(kp[u], kv);
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    float score = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 8; ++j) {
                      score += qv[h][j] * kv[j];
                    }
                    sc[u][h] = simd_sum(score);
                  }
                }
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  paged_direct_unpack8<T>(vp[u], vv);
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    const float score = sc[u][h];
                    float new_max = max(max_score[h], score);
                    float factor = metal::fast::exp(max_score[h] - new_max);
                    float exp_score = metal::fast::exp(score - new_max);
                    max_score[h] = new_max;
                    sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 8; ++j) {
                      o[h][j] = o[h][j] * factor + exp_score * vv[j];
                    }
                  }
                }
              }
              for (; i < hist_limit; i += BN, ++it) {
                const int lp = simd_shuffle(my_page, ushort(it));
                const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
                paged_direct_unpack8<T>(*((const device uint4*)(kbase + src)), kv);
                paged_direct_unpack8<T>(*((const device uint4*)(vbase_p + src)), vv);
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  float score = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    score += qv[h][j] * kv[j];
                  }
                  score = simd_sum(score);
                  float new_max = max(max_score[h], score);
                  float factor = metal::fast::exp(max_score[h] - new_max);
                  float exp_score = metal::fast::exp(score - new_max);
                  max_score[h] = new_max;
                  sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    o[h][j] = o[h][j] * factor + exp_score * vv[j];
                  }
                }
              }
            }

            // Pass 2: the newest key, if this simdgroup has one (i == i_new here).
            if (i < limit) {
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                float score = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  score += qv[h][j] * kn[j];
                }
                score = simd_sum(score);
                float new_max = max(max_score[h], score);
                float factor = metal::fast::exp(max_score[h] - new_max);
                float exp_score = metal::fast::exp(score - new_max);
                max_score[h] = new_max;
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  o[h][j] = o[h][j] * factor + exp_score * vn[j];
                }
              }
            }

            // Cross-simdgroup reduction in the reference order. The 8 * HPT output values
            // of each simdgroup are transposed through a padded buffer RB at a time; each
            // dimension's sum over the 32 simdgroups is the butterfly simd_sum performs
            // (xor 1, 2, 4, 8, 16), with a simdgroup's 8 dimensions exchanged so that
            // lane j ends with dimension j.
            const int out_d0 = int(simd_gid) * 8;
            const uint lb0 = simd_lid & 1u;
            const uint lb1 = (simd_lid >> 1) & 1u;
            const uint lb2 = (simd_lid >> 2) & 1u;
            constexpr int NV = 8 * HPT;
            constexpr int ROUNDS = (NV + RB - 1) / RB;
            float x[HPT][8];
            float factor[HPT];
            float total_sum[HPT];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROUNDS; ++r) {
              if (r > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if (r == 0 && simd_lid == 0) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  max_scores[h][simd_gid] = max_score[h];
                  sum_exp_scores[h][simd_gid] = sum_exp_score[h];
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const int f = r * RB + b;
                if (f < NV) {
                  outputs[b][simd_lid * BDP + simd_gid] = o[f / 8][f % 8];
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (r == 0) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  const float ms = max_scores[h][simd_lid];
                  const float new_max = simd_max(ms);
                  factor[h] = metal::fast::exp(ms - new_max);
                  total_sum[h] = simd_sum(sum_exp_scores[h][simd_lid] * factor[h]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const int f = r * RB + b;
                if (f < NV) {
                  x[f / 8][f % 8] = outputs[b][simd_gid * BDP + simd_lid] * factor[f / 8];
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              float a4[4];
              _Pragma("clang loop unroll(full)")
              for (int k2 = 0; k2 < 4; ++k2) {
                const float lo = x[h][2 * k2];
                const float hi = x[h][2 * k2 + 1];
                a4[k2] = (lb0 ? hi : lo) + simd_shuffle_xor(lb0 ? lo : hi, ushort(1));
              }
              float a2[2];
              _Pragma("clang loop unroll(full)")
              for (int k2 = 0; k2 < 2; ++k2) {
                const float lo = a4[2 * k2];
                const float hi = a4[2 * k2 + 1];
                a2[k2] = (lb1 ? hi : lo) + simd_shuffle_xor(lb1 ? lo : hi, ushort(2));
              }
              float acc = (lb2 ? a2[1] : a2[0]) + simd_shuffle_xor(lb2 ? a2[0] : a2[1], ushort(4));
              acc = acc + simd_shuffle_xor(acc, ushort(8));
              acc = acc + simd_shuffle_xor(acc, ushort(16));
              const float val = total_sum[h] == 0.0f ? acc : metal::precise::divide(acc, total_sum[h]);
              if (simd_lid < 8) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                PagedDirectSigmoid sig;
                const T attn_val = static_cast<T>(val);
                out[o_base + size_t(jl)] = attn_val * sig(g_pre[h]);
              }
            }
            """

    /// One window of the fast launch's bit check: `fastVerifyKernel` against
    /// the served verify launch on the same inputs (separate segment copies):
    /// output, fence, next offsets and the whole written segment. True when
    /// every word matches and both launches wrote their segment.
    private static func fastWindowMatches(
        dtype: DType, width qL: Int, keys n: Int, seed: UInt64, magnitude: Float
    ) throws -> Bool {
        let kvH = 2
        let qH = 16
        let frontier = n - qL
        let rowPages = (n + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let pageElements = kvH * pageSize * headDim
        let valueOffset = segmentPages * pageElements
        // Local page 0 stays unused; the row's pages are a permutation of the rest.
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func segment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let initial = segment()
        let segmentA = segment()
        let segmentB = segment()
        let queries =
            (MLXRandom.normal([1, qH, qL, headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)
        let keys = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 3))
            .asType(dtype)
        let values = MLXRandom.normal([1, qL, kvH, headDim], key: MLXRandom.key(seed + 4))
            .asType(dtype).transposed(0, 2, 1, 3)
        // The model's gate is a strided view; this one is too.
        let gate =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsets = MLXArray([Int32(frontier)])
        let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let previous = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        try checkedEval(initial, segmentA, segmentB, table, queries, keys, values, gate)
        func run(_ fast: Bool, _ storage: MLXArray) -> [MLXArray] {
            incumbentLaunch(
                dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: fast)([
                    queries, keys, values, gate, storage, table, offsets, meta, vbase,
                    previous, scale,
                ])
        }
        let reference = run(false, segmentA)
        let candidate = run(true, segmentB)
        guard reference.count == 3, candidate.count == 3 else { return false }
        let writtenA = depends(input: segmentA, dependencies: [reference[1]])
        let writtenB = depends(input: segmentB, dependencies: [candidate[1]])
        try checkedEval(reference + candidate + [writtenA, writtenB])
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        let before = bits(initial)
        let afterA = bits(writtenA)
        return afterA != before && bits(reference[0]) == bits(candidate[0])
            && reference[1].asArray(Int32.self) == candidate[1].asArray(Int32.self)
            && reference[2].asArray(Int32.self) == candidate[2].asArray(Int32.self)
            && afterA == bits(writtenB)
    }

    /// The fast launch's load-time bit check for `dtype` at every width it can
    /// serve (2 to 4 rows): short and long rows, windows that cross a page,
    /// the longest row, two input magnitudes. Returns the windows that
    /// differ (0: all equal).
    static func fastDiffering(dtype: DType) throws -> Int {
        let cases: [(width: Int, keys: Int)] = [
            (4, 600), (4, 642), (4, maximumKeys), (4, 37), (4, 5),
            (3, 515), (3, 649), (3, 34), (2, 640), (2, 529), (2, 3),
        ]
        var differing = 0
        for (index, c) in cases.enumerated() {
            for (seed, magnitude) in [(UInt64(41), Float(1)), (UInt64(43), Float(6))] {
                let same = try fastWindowMatches(
                    dtype: dtype, width: c.width, keys: c.keys,
                    seed: seed + UInt64(16 * index), magnitude: magnitude)
                if !same { differing += 1 }
            }
        }
        return differing
    }

    private static let kernelSource = """
            constexpr int BN = 32;
            constexpr int BD = 32;
            constexpr int D = 256;
            constexpr int S = 16;

            threadgroup float outputs[4][BN * BD];
            threadgroup float max_scores[BN];
            threadgroup float sum_exp_scores[BN];

            const int hg_idx = int(threadgroup_position_in_grid.x);
            const int q_seq_idx = int(threadgroup_position_in_grid.y);
            const uint lin = thread_index_in_threadgroup;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;

            const int N = meta[0];
            const int frontier = meta[1];
            const int qL = meta[2];
            const int bound0 = meta[3];
            const size_t v_offset = size_t(vbase[0]);

            // Fused single-writer in-place KV write for the window's L tokens.
            // Every threadgroup reads tokens [frontier, N) directly from k/v,
            // never from the newly written segment slots, so this is race-free.
            if (hg_idx == 0 && q_seq_idx == 0) {
              const int total_vecs = KVH * qL * 32;
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < total_vecs; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int row_t = vidx >> 5;
                const int wh = row_t / qL;
                const int wt = row_t % qL;
            #ifdef CBV2_PAGED_VERIFY_PLAN
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
            #else
                const int wpage = write_slots[wt * 2];
                const int wslot = write_slots[wt * 2 + 1];
            #endif
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t k_base =
                    int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3;
                const int64_t v_base =
                    int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (lin == 0) {
                fence[0] = previous[0] + 1;
            #ifdef CBV2_PAGED_VERIFY_PLAN
                next_offsets[0] = offsets[0] + qL;
            #endif
              }
            }

            const int q_head_base = hg_idx * HPT;
            const int kv_head_idx = q_head_base / GQA;
            const int d0 = int(simd_lid) * 8;
            const float q_scale = scale[0];

            float qv[HPT][8];
            float o[HPT][8];
            float max_score[HPT];
            float sum_exp_score[HPT];

            const int64_t q_s1 = q_strides[1];
            const int64_t q_s2 = q_strides[2];
            const int64_t q_s3 = q_strides[3];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const int qh = q_head_base + h;
              const int64_t qb =
                  int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }

            const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
            const int hist_limit = min(frontier, limit);
            float kv[8];
            float vv[8];

            // Pass 1: historical keys [0, hist_limit) read directly from paged segment.
            int i = int(simd_gid);
            for (; i < hist_limit; i += BN) {
              const int page = table[i >> 4];
              const int local_page = page - bound0;
              const size_t src =
                  (((size_t)local_page * KVH + size_t(kv_head_idx)) * S + size_t(i & 15)) * D
                  + size_t(d0);
              paged_direct_load8_aligned<T>(segment + src, kv);
              paged_direct_load8_aligned<T>(segment + v_offset + src, vv);
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                float score = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  score += qv[h][j] * kv[j];
                }
                score = simd_sum(score);
                float new_max = max(max_score[h], score);
                float factor = metal::fast::exp(max_score[h] - new_max);
                float exp_score = metal::fast::exp(score - new_max);
                max_score[h] = new_max;
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  o[h][j] = o[h][j] * factor + exp_score * vv[j];
                }
              }
            }

            // Pass 2: newest keys [frontier, limit) read directly from input k/v.
            if (i < limit) {
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (; i < limit; i += BN) {
                const int local_t = i - frontier;
                const int64_t kb =
                    int64_t(kv_head_idx) * k_s1 + int64_t(local_t) * k_s2 + int64_t(d0) * k_s3;
                const int64_t vb =
                    int64_t(kv_head_idx) * v_s1 + int64_t(local_t) * v_s2 + int64_t(d0) * v_s3;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  kv[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
                  vv[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
                }
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  float score = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    score += qv[h][j] * kv[j];
                  }
                  score = simd_sum(score);
                  float new_max = max(max_score[h], score);
                  float factor = metal::fast::exp(max_score[h] - new_max);
                  float exp_score = metal::fast::exp(score - new_max);
                  max_score[h] = new_max;
                  sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    o[h][j] = o[h][j] * factor + exp_score * vv[j];
                  }
                }
              }
            }

            // Cross-simdgroup reduction (exact sdpa_vector order, 4-bank buffer)
            // + fused sigmoid output gate into contiguous [1, qL, HQ * D] layout.
            const int64_t g_s1 = gate_strides[1];
            const int64_t g_s2 = gate_strides[2];
            const int64_t g_s3 = gate_strides[3];
            const int out_d0 = int(simd_gid) * 8;

            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              if (h > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if (simd_lid == 0) {
                max_scores[simd_gid] = max_score[h];
                sum_exp_scores[simd_gid] = sum_exp_score[h];
              }
            #ifdef CBV2_PAGED_VERIFY_PLAN
              // These stores are independent of max_scores and sum_exp_scores.
              // Publish all three arrays across the same barrier.
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][j];
              }
            #endif
              threadgroup_barrier(mem_flags::mem_threadgroup);
              float ms = max_scores[simd_lid];
              float new_max = simd_max(ms);
              float factor = metal::fast::exp(ms - new_max);
              float total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

            #ifndef CBV2_PAGED_VERIFY_PLAN
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][j];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            #endif
              float out_vals[8];
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
                out_vals[j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][4 + j];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
                out_vals[4 + j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
              }

              if (simd_lid == 0) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                const int64_t gb =
                    int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                PagedDirectSigmoid sig;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  const T attn_val = static_cast<T>(out_vals[j]);
                  const T g_val = gate[gb + int64_t(j) * g_s3];
                  out[o_base + size_t(j)] = attn_val * sig(g_val);
                }
              }
            }
            """

    // MARK: - K1: QSA q/k RMSNorm + partial rope in the prologue

    /// Widths serving takes K1 at: written only by `CBv2QSAQKPrologue.enable`
    /// at load, after the bit check and the race.
    nonisolated(unsafe) static var prologueWidths: Set<Int> = []
    /// K1's base is the fast launch (its bit check passed at load).
    nonisolated(unsafe) static var prologueOnFast = false
    nonisolated(unsafe) private static var prologueKernel: MLXFast.MLXFastKernel?
    nonisolated(unsafe) private static var prologueLaunches:
        [PrologueKey: MLXFast.MLXFastKernel.Launch] = [:]

    private struct PrologueKey: Hashable {
        let dtype: DType
        let qL: Int
    }

    /// Threadgroup bytes, base + K1 (Apple GPUs allow 32,768). Stock / lanes:
    /// `outputs[4][1024]` + two `[32]` floats = 16,640. Tail: `xch[6 * 1024]`
    /// + `xms[2 * HPT * 32]` floats = 24,832 / 25,088. Fast: `outputs[6][32 * 33]`
    /// + two `[HPT][32]` floats = 25,600 / 25,856. K1: `tq[HPT][256]` +
    /// `tk[2][4][256]` of T = 4,608 / 5,120. Largest: fast + K1, HPT 2 = 30,976.
    static func prologueThreadgroupBytes(tail: Bool, hpt: Int, fast: Bool = false) -> Int {
        let base =
            fast
            ? (6 * 32 * 33 + 2 * hpt * 32) * 4
            : tail ? (6 * 1024 + 2 * hpt * 32) * 4 : (4 * 1024 + 64) * 4
        return base + (hpt + 2 * 4) * headDim * 2
    }

    /// Replaces the row kernel's indexing: SIMD group `task` < HPT takes query
    /// row (q_head_base + task, q_seq_idx); the next KVH * qL take key row
    /// (h, l) = ((task - HPT) / qL, (task - HPT) % qL). Writes its own row.
    private static let prologueRowHeader = """
        const uint lane = simd_lid;
        const uint L = min(uint(qL), 4u);
        const bool is_q = task < q_tasks;
        const uint heads = is_q ? uint(HQ) : uint(KVH);
        const uint kt = is_q ? 0u : task - q_tasks;
        const uint l = is_q ? uint(q_seq_idx) : kt % L;
        const uint h = is_q ? uint(hg_idx * HPT) + task : kt / L;
        const uint b = 0u;
        const int64_t base = is_q
            ? int64_t(l) * q_strides[1] + int64_t(h) * q_strides[2]
            : int64_t(l) * k_strides[1] + int64_t(h) * k_strides[2];
        const int64_t step = is_q ? q_strides[3] : k_strides[3];
        threadgroup T* qk_dst = is_q ? &tq[task][0] : &tk[h][l][0];
        """

    private static let prologueBlockHead = """
        // K1 prologue (QSA q/k RMSNorm + partial rope). SIMD group `task` < HPT
        // normalizes query row (q_head_base + task, q_seq_idx); the next KVH * qL
        // groups normalize every key row of the window (the writer needs all of
        // them). Each runs `qwen4_qsa_qk_norm_rope_lanes`' row body verbatim on its
        // own threadgroup row (its only scratch): simdgroup barriers only inside.
        threadgroup T tq[HPT][D];
        threadgroup T tk[KVH][4][D];
        {
          const uint task = simd_gid;
          const uint q_tasks = uint(HPT);
          if (task < q_tasks + uint(KVH) * min(uint(qL), 4u)) {

        """

    private static let prologueBlockTail = """

          }
        }
        // One unconditional barrier: all 32 SIMD groups, after every row is written.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        """

    /// The writer's copy from a threadgroup row: the same eight 16-bit words
    /// in one 16-byte store as `paged_direct_copy8_to_seg`.
    private static let prologueHelper = """

        template <typename T>
        inline void paged_direct_copy8_tg_to_seg(device T* dst, const threadgroup T* src) {
          ushort2 a = ushort2(as_type<ushort>(src[0]), as_type<ushort>(src[1]));
          ushort2 b = ushort2(as_type<ushort>(src[2]), as_type<ushort>(src[3]));
          ushort2 c = ushort2(as_type<ushort>(src[4]), as_type<ushort>(src[5]));
          ushort2 d = ushort2(as_type<ushort>(src[6]), as_type<ushort>(src[7]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }

        """

    /// Builds K1's kernel: `row` (`qwen4_qsa_qk_norm_rope_lanes`' source) as
    /// the prologue of the verify kernel this process serves (tail, lanes or
    /// stock: `incumbentLaunch`'s choice, so run after their checks). Every
    /// edit must find its one anchor; the row body may hold no threadgroup
    /// barrier. Returns the base and its threadgroup bytes; nil: K1 stays off.
    static func buildPrologue(rowSource row: String) -> (base: String, bytes: Int)? {
        prologueWidths = []
        prologueKernel = nil
        prologueOnFast = false
        cacheLock.withLock { prologueLaunches = [:] }
        func once(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let first = "const uint lane = thread_index_in_simdgroup;"
        let last = "const int64_t step = is_q ? xq_strides[3] : xk_strides[3];"
        guard row.components(separatedBy: first).count == 2,
            row.components(separatedBy: last).count == 2,
            let lo = row.range(of: first), let hi = row.range(of: last),
            lo.lowerBound < hi.lowerBound
        else { return nil }
        let rows: String =
            String(row[..<lo.lowerBound]) + prologueRowHeader + String(row[hi.upperBound...])
        guard
            let r1 = once(
                rows,
                "const int offset = int(offs[(offs_shape[0] == 1 ? 0 : b) * offs_strides[0]]);",
                "const int offset = int(offsets[0]);"),
            let r2 = once(
                r1, "const device T* xr = (is_q ? xq : xk) + base;",
                "const device T* xr = (is_q ? q : k) + base;"),
            let r3 = once(r2, "threadgroup T normed[ROT];", "threadgroup T* normed = qk_dst;"),
            let body = once(
                r3, "device T* out = (is_q ? yq : yk) + size_t(orow) * D;",
                "threadgroup T* out = qk_dst;"),
            ![
                "threadgroup_barrier", "xq", "xk", "offs_", "yq", "yk",
                "thread_index_in_simdgroup", "threadgroup_position_in_grid",
            ].contains(where: { body.contains($0) })
        else { return nil }
        // The fast launch once its bf16 bit check passed (K1's own check and
        // race then gate each width), else the verify kernel serving chose.
        let onFast = fastEnabled && prologueFastEnabled && fastDType == .bfloat16
        let fast = onFast ? fastKernelSource : nil
        let tail = fast == nil && tailVerified ? tailSource : nil
        let lanes = fast == nil && lanesVerified ? lanesSource : nil
        let base = fast ?? tail ?? lanes ?? kernelSource
        let bytes = prologueThreadgroupBytes(tail: tail != nil, hpt: 2, fast: fast != nil)
        let marker =
            fast != nil
            ? "// Fused single-writer in-place KV write, as in the verify launch."
            : "// Fused single-writer in-place KV write for the window's L tokens."
        // The newest keys: the fast launch reads its one key before the loop.
        let newest = fast != nil ? "kn[j]" : "kv[j]"
        guard bytes <= 32_768,
            let p0 = once(base, marker, prologueBlockHead + body + prologueBlockTail + marker),
            let p1 = once(
                p0, "qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);",
                "qv[h][j] = q_scale * static_cast<float>(tq[h][d0 + j]);"),
            let p2 = once(
                p1, newest + " = static_cast<float>(k[kb + int64_t(j) * k_s3]);",
                newest + " = static_cast<float>(tk[kv_head_idx][local_t][d0 + j]);"),
            let p3 = once(
                p2, "paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);",
                "paged_direct_copy8_tg_to_seg<T>(segment + dst, &tk[wh][wt][vec_d * 8]);")
        else { return nil }
        let source: String = p3
        prologueKernel = MLXFast.metalKernel(
            name: "cbv2_paged_verify_sdpa_qk_prologue",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale", "wq", "wk", "eps", "log_base",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: source,
            header: (fast != nil ? fastHeader : kernelHeader) + prologueHelper
                + "#define CBV2_PAGED_VERIFY_PLAN 1\n",
            ensureRowContiguous: false,
            mutableInputs: ["segment"])
        prologueOnFast = fast != nil
        return (fast != nil ? "fast" : tail != nil ? "tail" : lanes != nil ? "lanes" : "stock", bytes)
    }

    /// K1's launch for a width: HPT 1 (L 1, 2) or 2 (L 3, 4), DO_CAUSAL L > 1.
    private static func prologueLaunch(dtype: DType, qL: Int) -> MLXFast.MLXFastKernel.Launch? {
        guard let prologueKernel, (1 ... 4).contains(qL) else { return nil }
        return cacheLock.withLock {
            if let cached = prologueLaunches[PrologueKey(dtype: dtype, qL: qL)] { return cached }
            let hpt = qL >= 3 ? 2 : 1
            var template: [(String, any KernelTemplateArg)] = [
                ("T", dtype), ("KVH", 2), ("HQ", 16), ("GQA", 8), ("HPT", hpt),
                ("DO_CAUSAL", qL > 1), ("ROT", 64), ("CONTRACT", 2),
            ]
            // One key per load batch: with the prologue, UNR 2 at HPT 2 ran 15-25%
            // slower than K1 on the tail kernel (M3 Max); UNR 1 runs about 10% faster.
            if prologueOnFast { template.append(("UNR", 1)) }
            let launch = prologueKernel.prepare(
                template: template,
                grid: (1024 * 16 / hpt, qL, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: [[1, qL, 16 * headDim], [1], [1]],
                outputDTypes: [dtype, .int32, .int32])
            if prologueLaunches.count < launchCacheLimit {
                prologueLaunches[PrologueKey(dtype: dtype, qL: qL)] = launch
            }
            return launch
        }
    }

    /// Serving: K1 where its width passed the load-time check and race, the
    /// window is table-addressed and the layer is Qwen4 A3B's (16 / 2 heads).
    private static func prologueOutputs(
        _ raw: CBv2QSARawQK, values: MLXArray, gate: MLXArray, storage: MLXArray,
        table: MLXArray, offsets: MLXArray, meta: MLXArray, vbase: MLXArray,
        previous: MLXArray, scale: MLXArray, dtype: DType, qH: Int, kvH: Int, qL: Int,
        addressed: Bool
    ) -> [MLXArray]? {
        guard addressed, prologueWidths.contains(qL), qH == 16, kvH == 2,
            !prologueOnFast || fastDType == dtype
        else { return nil }
        return launchPrologue(
            raw, values: values, gate: gate, storage: storage, table: table, offsets: offsets,
            meta: meta, vbase: vbase, previous: previous, scale: scale, dtype: dtype, qL: qL)
    }

    /// K1's lazy launch node (serving and the load-time check): nil before
    /// anything is built when an operand does not have the checked form.
    static func launchPrologue(
        _ raw: CBv2QSARawQK, values: MLXArray, gate: MLXArray, storage: MLXArray,
        table: MLXArray, offsets: MLXArray, meta: MLXArray, vbase: MLXArray,
        previous: MLXArray, scale: MLXArray, dtype: DType, qL: Int
    ) -> [MLXArray]? {
        guard verifyPlanEnabled, (1 ... 4).contains(qL),
            offsets.dtype == .int32, offsets.ndim == 1, offsets.dim(0) == 1,
            raw.xq.shape == [1, qL, 16, headDim], raw.xk.shape == [1, qL, 2, headDim],
            raw.xq.dtype == dtype, raw.xk.dtype == dtype,
            raw.wq.shape == [headDim], raw.wk.shape == [headDim],
            raw.wq.dtype == dtype, raw.wk.dtype == dtype,
            raw.eps.dtype == .float32, raw.eps.size == 1,
            raw.logBase.dtype == .float32, raw.logBase.size == 1,
            raw.rotaryDim == 64,
            let launch = prologueLaunch(dtype: dtype, qL: qL),
            let outputs = try? withError({
                launch([
                    raw.xq, raw.xk, values, gate, storage, table, offsets, meta, vbase,
                    previous, scale, raw.wq, raw.wk, raw.eps, raw.logBase,
                ])
            }), outputs.count == 3
        else { return nil }
        return outputs
    }

    /// Local pages of K1's load-time segment: table entries are 1...71.
    static let probePages = 72
    static var probeHalf: Int { probePages * 2 * pageSize * headDim }

    /// K1's load-time window: the incumbent (`incumbentQK`, then the launch
    /// `writeAndAttendGated` would build) or K1, on the same operands.
    /// [out, fence, next offsets]; nil when a launch could not be built.
    static func probeWindow(
        prologue: Bool, raw: CBv2QSARawQK, incumbentQK: CBv2QSAQKPrologue.IncumbentQK,
        values: MLXArray, gate: MLXArray, storage: MLXArray, table: MLXArray,
        slots: MLXArray, meta: MLXArray, previous: MLXArray, qL: Int
    ) -> [MLXArray]? {
        let vbase = cachedVBase(probeHalf)
        let scale = cachedScale(0.0625)
        if prologue {
            return launchPrologue(
                raw, values: values, gate: gate, storage: storage, table: table,
                offsets: raw.offsets, meta: meta, vbase: vbase, previous: previous, scale: scale,
                dtype: raw.xq.dtype, qL: qL)
        }
        guard let qk = incumbentQK(raw.xq, raw.xk, raw.offsets) else { return nil }
        let plan = verifyPlanEnabled && (2 ... 4).contains(qL)
        let launch = incumbentLaunch(
            dtype: raw.xq.dtype, kvH: 2, qH: 16, qL: qL, verifyPlan: plan,
            fast: plan && fastServes(width: qL, dtype: raw.xq.dtype))
        guard
            let outputs = try? withError({
                launch([
                    qk.queries, qk.keys, values, gate, storage, table, plan ? raw.offsets : slots,
                    meta, vbase, previous, scale,
                ])
            }), outputs.count == (plan ? 3 : 2)
        else { return nil }
        return [outputs[0], outputs[1], plan ? outputs[2] : raw.offsets + Int32(qL)]
    }

    nonisolated(unsafe) private static var prologueCount = 0
    static func recordPrologue() { lock.withLock { prologueCount += 1 } }
    static func prologueSnapshot() -> Int { lock.withLock { prologueCount } }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (decode: 0, verify: 0)
    static func record(width: Int) {
        lock.withLock { if width == 1 { counts.decode += 1 } else { counts.verify += 1 } }
    }
    static func snapshot() -> (decode: Int, verify: Int) { lock.withLock { counts } }
}

/// Load-time entry of the gate lanes (`PagedDirectVectorSDPA.preCheckLanes`).
public enum CBv2SDPAGateLanes {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_GATE_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public static func preCheck() throws -> Int? { try PagedDirectVectorSDPA.preCheckLanes() }
}

/// Load-time entry of the shorter verify tail (`PagedDirectVectorSDPA.preCheckTail`).
public enum CBv2SDPATail {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public static func preCheck() throws -> Int? { try PagedDirectVectorSDPA.preCheckTail() }
}

/// The raw QSA q/k rows and the q/k norm + rope operands K1
/// (`CBv2QSAQKPrologue`) reads in place of the normalized, rotated q/k.
public struct CBv2QSARawQK {
    /// `[1, L, HQ, 256]`: the query half of the projection's [query, gate] pairs.
    public let xq: MLXArray
    /// `[1, L, KVH, 256]`: the key projection rows.
    public let xk: MLXArray
    /// q_norm / k_norm weights, `[256]` in the activation dtype.
    public let wq: MLXArray
    public let wk: MLXArray
    /// `[1]` float32 epsilon and log2(rope base), the q/k kernel's own arrays.
    public let eps: MLXArray
    public let logBase: MLXArray
    /// The rope offsets the q/k kernel read: the layer cache's own
    /// `positionOffsets` array (`PagedLayerCache` checks identity).
    public let offsets: MLXArray
    public let rotaryDim: Int

    public init(
        xq: MLXArray, xk: MLXArray, wq: MLXArray, wk: MLXArray, eps: MLXArray,
        logBase: MLXArray, offsets: MLXArray, rotaryDim: Int
    ) {
        self.xq = xq
        self.xk = xk
        self.wq = wq
        self.wk = wk
        self.eps = eps
        self.logBase = logBase
        self.offsets = offsets
        self.rotaryDim = rotaryDim
    }
}

/// K1, `QSA_QK_PROLOGUE`: the QSA q/k RMSNorm + partial rope run by the
/// direct paged SDPA's own threadgroups before they attend, so a dense B1
/// window of one to four tokens takes one launch where it took two. Off
/// until `enable` lists a width that passed the bit check and the race.
/// Kill: `DARKBLOOM_QWEN4_QSA_QK_PROLOGUE=0` (also `false/no/off`).
public enum CBv2QSAQKPrologue {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_QK_PROLOGUE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// The incumbent q/k launch: (xq, xk, offsets) -> rotated `[1, H, L, D]` q / k.
    public typealias IncumbentQK = (MLXArray, MLXArray, MLXArray) -> (
        queries: MLXArray, keys: MLXArray
    )?

    /// One attention layer's q/k norm weights and the q/k kernel's scalars.
    public struct Weights {
        public let wq: MLXArray
        public let wk: MLXArray
        public let eps: MLXArray
        public let logBase: MLXArray
        public init(wq: MLXArray, wk: MLXArray, eps: MLXArray, logBase: MLXArray) {
            self.wq = wq
            self.wk = wk
            self.eps = eps
            self.logBase = logBase
        }
    }

    /// Builds the kernel from the q/k lanes row source (one text for both).
    public static func register(rowSource: String) -> (base: String, bytes: Int)? {
        guard isEnabled, PagedDirectVectorSDPA.isEnabled else { return nil }
        return PagedDirectVectorSDPA.buildPrologue(rowSource: rowSource)
    }

    /// The widths serving may take (load only; empty turns K1 off).
    public static func enable(widths: Set<Int>) {
        PagedDirectVectorSDPA.prologueWidths =
            isEnabled ? widths.filter { (1 ... 4).contains($0) } : []
    }

    public static func accepts(width: Int) -> Bool {
        PagedDirectVectorSDPA.prologueWidths.contains(width)
    }

    /// K1 launches so far (bench logs and tests).
    public static func launches() -> Int { PagedDirectVectorSDPA.prologueSnapshot() }

    /// Every load-time window of `width`: differing words of the output, the
    /// fence, the next offsets and the whole mutated segment, summed; -1 when
    /// a launch failed or a window left its segment unchanged.
    public static func differing(
        width: Int, weights: Weights, incumbent: @escaping IncumbentQK
    ) throws -> Int {
        // (frontier, scale, NaN / Inf / -0 rows, strided keys, table under 8 pages)
        let cases: [(Int, Float, Bool, Bool, Bool)] = [
            (0, 0.5, false, false, false), (15, 4, false, false, false),
            (16, 0.01, false, false, false), (577, 0.5, false, true, false),
            (1019, 4, false, false, false), (15, 1, true, false, false),
            (577, 0.01, true, true, false), (0, 4, false, false, true),
            (15, 0.5, true, false, true),
        ]
        var total = 0
        for (index, c) in cases.enumerated() {
            guard
                let probe = Probe(
                    width: width, frontier: c.0, seed: UInt64(31_000 + width * 100 + index),
                    scale: c.1, poison: c.2, stridedKeys: c.3, shortTable: c.4,
                    weights: weights, incumbent: incumbent)
            else { return -1 }
            let differing = try probe.differing()
            guard differing >= 0 else { return -1 }
            total += differing
        }
        return total
    }

    /// One synthetic window, bounds-safe by construction: a 72-page segment, a
    /// table of local pages 1...71 (64 entries, or just the pages the window
    /// reaches), frontier + width <= 1023 (`maximumKeys`), the layer's real
    /// q/k norm weights. `meta` and `table` have serving's element counts,
    /// so each check compiles and runs serving's kernel variant.
    public final class Probe {
        let width: Int
        let raw: CBv2QSARawQK
        let incumbent: IncumbentQK
        let values: MLXArray
        let gate: MLXArray
        let table: MLXArray
        let slots: MLXArray
        let meta: MLXArray
        let storageSeed: UInt64
        private var racers: [MLXArray] = []
        private var chain: MLXArray?

        public init?(
            width: Int, frontier: Int, seed: UInt64, scale: Float, poison: Bool = false,
            stridedKeys: Bool = false, shortTable: Bool = false, weights: Weights,
            incumbent: @escaping IncumbentQK
        ) {
            let pageSize = PagedDirectVectorSDPA.pageSize
            let totalKeys = frontier + width
            guard (1 ... 4).contains(width), frontier >= 0,
                totalKeys <= PagedDirectVectorSDPA.maximumKeys,
                weights.wq.dtype == .bfloat16 || weights.wq.dtype == .float16
            else { return nil }
            let dtype = weights.wq.dtype
            func normal(_ shape: [Int], _ key: UInt64) -> MLXArray {
                (MLXRandom.normal(shape, key: MLXRandom.key(key)) * scale).asType(dtype)
            }
            var pair = normal([1, width, 16, 512], seed)
            var keyRows =
                stridedKeys
                ? normal([1, width, 256, 2], seed + 1) : normal([1, width, 2, 256], seed + 1)
            if poison {
                // A NaN payload, +Inf and -0 in query rows, a NaN gate; -Inf and
                // a NaN in key rows (positions in the generated layout).
                pair = Self.poison(
                    pair,
                    [
                        (3 * 512 + 7, 0x7FA5), (3 * 512 + 100, 0x7F80),
                        (((width - 1) * 16 + 9) * 512 + 200, 0x8000), (5 * 512 + 259, 0x7FB0),
                    ])
                keyRows = Self.poison(
                    keyRows, [(((width - 1) * 2 + 1) * 256 + 40, 0xFF80), (255, 0x7FC1)])
            }
            let halves = pair.split(parts: 2, axis: -1)
            raw = CBv2QSARawQK(
                xq: halves[0], xk: stridedKeys ? keyRows.transposed(0, 1, 3, 2) : keyRows,
                wq: weights.wq, wk: weights.wk, eps: weights.eps, logBase: weights.logBase,
                offsets: MLXArray([Int32(frontier)]), rotaryDim: 64)
            gate = halves[1]
            values = normal([1, width, 2, 256], seed + 2).transposed(0, 2, 1, 3)
            let reached = (totalKeys + pageSize - 1) / pageSize
            let host = (0 ..< (shortTable ? reached : 64)).map { Int32(1 + ($0 * 29) % 71) }
            table = MLXArray(host)
            var packed = [Int32](repeating: 0, count: max(8, width * 2))
            for t in 0 ..< width {
                packed[t * 2] = host[(frontier + t) / pageSize]
                packed[t * 2 + 1] = Int32((frontier + t) % pageSize)
            }
            slots = MLXArray(packed)
            meta =
                width == 1
                ? MLXArray([Int32(totalKeys), Int32(frontier), 1, 0, 0, 0, 0, 0])
                : MLXArray([Int32(totalKeys), Int32(frontier), Int32(width), 0])
            storageSeed = seed + 3
            self.width = width
            self.incumbent = incumbent
        }

        static func poison(_ x: MLXArray, _ marks: [(Int, UInt16)]) -> MLXArray {
            let positions = MLXArray((0 ..< x.size).map { Int32($0) }).reshaped(x.shape)
            var bits = x.view(dtype: .uint16)
            for (at, value) in marks where at < x.size {
                bits = which(positions .== Int32(at), MLXArray(value), bits)
            }
            return bits.view(dtype: x.dtype)
        }

        func storage(_ offset: UInt64 = 0) -> MLXArray {
            MLXRandom.normal(
                [2 * PagedDirectVectorSDPA.probeHalf], key: MLXRandom.key(storageSeed + offset)
            ).asType(raw.xq.dtype)
        }

        func window(prologue: Bool, raw: CBv2QSARawQK, storage: MLXArray, previous: MLXArray)
            -> [MLXArray]?
        {
            PagedDirectVectorSDPA.probeWindow(
                prologue: prologue, raw: raw, incumbentQK: incumbent, values: values, gate: gate,
                storage: storage, table: table, slots: slots, meta: meta, previous: previous,
                qL: width)
        }

        /// Both arms on segments of the same bytes: differing words (output,
        /// fence, next offsets, whole segment); -1 if either failed to build
        /// or left its segment as it was.
        public func differing() throws -> Int {
            let zero = MLXArray([Int32(0)])
            let initial = storage()
            let first = storage()
            let second = storage()
            guard let a = window(prologue: false, raw: raw, storage: first, previous: zero),
                let b = window(prologue: true, raw: raw, storage: second, previous: zero)
            else { return -1 }
            let segmentA = depends(input: first, dependencies: [a[1]])
            let segmentB = depends(input: second, dependencies: [b[1]])
            try checkedEval(a + b + [segmentA, segmentB, initial])
            func count(_ x: MLXArray, _ y: MLXArray) -> Int {
                notEqual(x, y).asType(.int32).sum().item(Int.self)
            }
            func words(_ x: MLXArray) -> MLXArray { x.view(dtype: .uint16) }
            guard count(words(initial), words(segmentA)) > 0,
                count(words(initial), words(segmentB)) > 0
            else { return -1 }
            return count(words(a[0]), words(b[0])) + count(a[1], b[1]) + count(a[2], b[2])
                + count(words(segmentA), words(segmentB))
        }

        /// The race's three segments and operands, evaluated before timing.
        public func prepareRace() throws {
            racers = (0 ..< 3).map { storage(UInt64(10 + $0)) }
            try checkedEval(racers + [raw.xq, raw.xk, values, gate, table, slots, meta])
        }

        /// One `Qwen4ExpKernelChoice` run. The three runs of a sample are
        /// chained as consecutive layers are: each window's q/k rows and fence
        /// wait on the previous window's fence, so the incumbent's q/k launch
        /// cannot overlap the previous attention.
        public func raceRun(prologue: Bool, index: Int) -> [MLXArray] {
            if index == 0 { chain = nil }
            let link = CBv2QSARawQK(
                xq: chain.map { depends(input: raw.xq, dependencies: [$0]) } ?? raw.xq,
                xk: chain.map { depends(input: raw.xk, dependencies: [$0]) } ?? raw.xk,
                wq: raw.wq, wk: raw.wk, eps: raw.eps, logBase: raw.logBase,
                offsets: raw.offsets, rotaryDim: raw.rotaryDim)
            guard !racers.isEmpty,
                let out = window(
                    prologue: prologue, raw: link, storage: racers[index % racers.count],
                    previous: chain ?? MLXArray([Int32(0)]))
            else { return [] }
            chain = out[1]
            return out
        }
    }
}

/// `QSA_SDPA_FAST`: the fast paged verify launch (`PagedDirectVectorSDPA`,
/// PR #136's `fastVerifyKernel`). Off until `enable` lists a width that
/// passed the bit check and the race. Run before K1's prepare: K1 builds on
/// the fast launch once the bit check passes (`..._QSA_QK_PROLOGUE_FAST=0`: not).
/// Kill: `DARKBLOOM_QWEN4_QSA_SDPA_FAST=0` (also `false/no/off`).
public enum CBv2QSASDPAFast {
    public static var isEnabled: Bool {
        PagedDirectVectorSDPA.fastEnabled && PagedDirectVectorSDPA.isEnabled
    }

    /// Windows of the load-time bit check that differ from the served
    /// verify launch (0: every word equal).
    public static func differing(dtype: DType) throws -> Int {
        try PagedDirectVectorSDPA.fastDiffering(dtype: dtype)
    }

    /// After the bit check: its dtype (nil: failed) and the widths that won
    /// the race (load only; empty keeps the served verify launch).
    public static func enable(widths: Set<Int>, dtype: DType?) {
        let on = isEnabled && dtype != nil
        PagedDirectVectorSDPA.fastWidths = on ? widths.filter { (2 ... 4).contains($0) } : []
        PagedDirectVectorSDPA.fastDType = on ? dtype : nil
    }

    public static func widths() -> Set<Int> { PagedDirectVectorSDPA.fastWidths }

    /// One width's race: a window at 577 keys of history (the scoring
    /// regime), three segments, the three runs of a sample chained by the
    /// fence as consecutive layers are.
    public final class Race {
        let width: Int
        let dtype: DType
        let queries: MLXArray
        let keys: MLXArray
        let values: MLXArray
        let gate: MLXArray
        let table: MLXArray
        let offsets: MLXArray
        let meta: MLXArray
        let vbase: MLXArray
        let scale: MLXArray
        let valueOffset: Int
        private var segments: [MLXArray] = []
        private var chain: MLXArray?

        public init?(width: Int, dtype: DType, frontier: Int = 577, seed: UInt64 = 52_000) {
            let pageSize = PagedDirectVectorSDPA.pageSize
            let headDim = PagedDirectVectorSDPA.headDim
            let n = frontier + width
            guard (2 ... 4).contains(width), n <= PagedDirectVectorSDPA.maximumKeys,
                dtype == .bfloat16 || dtype == .float16
            else { return nil }
            let rowPages = (n + pageSize - 1) / pageSize
            let segmentPages = rowPages + 3
            func normal(_ shape: [Int], _ key: UInt64) -> MLXArray {
                MLXRandom.normal(shape, key: MLXRandom.key(seed + key)).asType(dtype)
            }
            queries = normal([1, 16, width, headDim], 1)
            keys = normal([1, 2, width, headDim], 2)
            values = normal([1, width, 2, headDim], 3).transposed(0, 2, 1, 3)
            gate = normal([1, width, 16, 2 * headDim], 4)[0..., 0..., 0..., ..<headDim]
            // Descending local pages 1...rowPages: every page crossing jumps.
            table = MLXArray((0 ..< rowPages).map { Int32(rowPages - $0) })
            offsets = MLXArray([Int32(frontier)])
            meta = MLXArray([Int32(n), Int32(frontier), Int32(width), 0])
            valueOffset = segmentPages * 2 * pageSize * headDim
            vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
            scale = MLXArray([Float(0.0625)])
            self.width = width
            self.dtype = dtype
        }

        /// The three segments and operands, evaluated before timing.
        public func prepare() throws {
            segments = (0 ..< 3).map {
                MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(UInt64(60 + $0)))
                    .asType(dtype)
            }
            try checkedEval(
                segments + [queries, keys, values, gate, table, offsets, meta, vbase, scale])
        }

        /// One `Qwen4ExpKernelChoice` run: the fast launch or the served one.
        public func run(fast: Bool, index: Int) -> [MLXArray] {
            if index == 0 { chain = nil }
            guard segments.count == 3 else { return [] }
            let launch = PagedDirectVectorSDPA.incumbentLaunch(
                dtype: dtype, kvH: 2, qH: 16, qL: width, verifyPlan: true, fast: fast)
            guard
                let out = try? withError({
                    launch([
                        queries, keys, values, gate, segments[index % 3], table, offsets, meta,
                        vbase, chain ?? MLXArray([Int32(0)]), scale,
                    ])
                }), out.count == 3
            else { return [] }
            chain = out[1]
            return out
        }
    }
}
