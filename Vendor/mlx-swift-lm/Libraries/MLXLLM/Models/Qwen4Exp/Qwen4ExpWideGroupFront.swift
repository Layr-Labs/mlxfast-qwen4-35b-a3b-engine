// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Grouped MoE front (gate_up) for the wide verify windows (16..32 rows). The
// stock wide front (`Qwen4ExpExpertFront.wideWindowsLaunch`) runs one
// threadgroup per (token, expert, tile): every routed slot re-reads and
// re-decodes its expert's 4-bit gate/up rows, and the shared expert is read per
// token. Here the 8 * rows slots are bucketed by expert with the same packet
// route as `Qwen4ExpWideGroupTail`; each packet of at most four slots of one
// expert loads and decodes the expert's gate/up weight words once and applies
// them to every slot of the packet. The shared expert and router tiles are the
// stock wide front's own launches (`Qwen4ExpExpertFront.wideSharedLaunch`), and
// the router uses a fixed eight-rank merge for each complete row.
//
// Every per-lane expression, the dot product order and the lane-sum butterfly
// are the stock ones, so the output is bit-identical; it is bit-checked against
// the stock wide front at load and falls back on any difference. The grouped
// front is raced against the stock front on real banks and selected only when
// it wins.
//
// Kill switch: `DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT=0`.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideGroupFront {
	typealias Launch = MLXFast.MLXFastKernel.Launch

	static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GROUPED_FRONT")

	/// `DARKBLOOM_QWEN4_WIDE_SHARED_FOUR=0`: the stock shared tiles, which read
	/// the shared expert's weights once per token.
	static let sharedFourEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_FOUR")
	/// `DARKBLOOM_QWEN4_WIDE_SHARED_LATE=1`: run those tiles beside the packets
	/// instead of beside the router.
	static let sharedLate =
		Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_LATE"] == "1"

	/// Where the shared expert's two launches go in a front with tiles. MLX sets its barriers from the order of the launches, and the
	/// graph alone puts the product beside the tail's short first launch, where it runs nearly by itself.
	/// router: packed beside the router's product, multiplied beside the router; tiles: packed beside the route, multiplied as the
	/// last of the tiles and the packets; first: packed beside the rows of the tiles, multiplied before the tiles and the packets;
	/// finish: packed as for tiles, multiplied beside the recompute that ends the front; graph: no order given.
	enum SharedPlace: String { case router, first, tiles, finish, graph }
	/// `DARKBLOOM_QWEN4_WIDE_SHARED_PLACE=router|first|tiles|finish|graph`, for every width. Unset: `first` at the widths of
	/// `sharedFirstRows`, tiles at the others. Before `first` was there, a decode of 128 rows / 24 + 104 rows took
	/// 69.3 / 86.6 ms on an M5 Max with graph, 68.9 / 85.7 with router, 68.8 / 85.9 with finish, 68.6 / 85.3 with tiles.
	private static let sharedPlaceSet = SharedPlace(
		rawValue: (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_PLACE"] ?? "").lowercased())
	/// The product is nearly all arithmetic. As the last launch it runs by itself once the packets have stopped reading; as the first
	/// it takes about 20 us less a layer at 104 and at 128 rows. `DARKBLOOM_QWEN4_FRONT_SHARED_FIRST=0`: the last, as before.
	private static let sharedFirstRows: Set<Int> = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_SHARED_FIRST") ? [104, 128] : []
	static func sharedPlace(rows: Int) -> SharedPlace { sharedPlaceSet ?? (sharedFirstRows.contains(rows) ? .first : .tiles) }
	/// The replay's front: the settled product behind the routed experts, its rows still beside the route. `DARKBLOOM_QWEN4_REPLAY_SHARED_LAST=0`: before them.
	private static let replaySharedLast = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_SHARED_LAST")
	/// The tail's own cut runs beside the one launch of the routed experts, which does not read it, instead of beside the route in front of it.
	/// From `a120fdd5` (Meganpark980320). `DARKBLOOM_QWEN4_REPLAY_CUT_LATE=0`: beside the route.
	private static let replayCutLate = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_CUT_LATE")
	/// `DARKBLOOM_QWEN4_WIDE_SHARED_PLACE_ALL=1`: the same in the fronts without tiles.
	static let sharedPlaceAll = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_SHARED_PLACE_ALL"] == "1"

	/// `DARKBLOOM_QWEN4_WIDE_SHARED_SUM8=0`: disable piggybacked `sums8` + multi-SG shared front.
	static let sharedSum8Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_SHARED_SUM8")
	/// Four packed rows at 104 rows: the vector pass below uses 192 jobs per strip in bands of
	/// 64 instead of E's 128 / 128 (other widths and forms keep E). Opt-in
	/// (`DARKBLOOM_QWEN4_GF_ROWTILES_W104=1`): both widths serve E (SG32 / J128 / B128 / run 1)
	/// unless this is set.
	static let rowTilesW104Schedule = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_ROWTILES_W104"]?
		.trimmingCharacters(in: .whitespacesAndNewlines) == "1"
	/// Fractional gate/up codes on the packed rows. Off by default: with the vector pass the
	/// plain packed rows are faster. `DARKBLOOM_QWEN4_GF_ROWTILES_FRACTION=1` races it again.
	static let rowTilesFraction = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_ROWTILES_FRACTION"]?
		.trimmingCharacters(in: .whitespacesAndNewlines) == "1"

	struct SharedPair {
		let bank: Qwen4ExpWideWindow.MatrixBank
		let prep: Launch, dot: Launch
		var bound: [MLXArray]?
		/// Both products, the activation and the gate logit on the matrix units instead (`Qwen4ExpSettledGateUp`), where the product comes first.
		var settled: Qwen4ExpSettledGateUp.Plan? = nil
		var settledBound: [MLXArray]? = nil

		func lookup(_ a: [MLXArray]) -> [MLXArray]? {
			guard bank.stream == .default, a.count == 6,
				let g = Qwen4ExpWideWindow.MatrixBank.key(a[0], a[1], a[2]),
				let u = Qwen4ExpWideWindow.MatrixBank.key(a[3], a[4], a[5]),
				let gate = bank.entries[g], let up = bank.entries[u]
			else { return nil }
			return gate + up
		}

		func apply(_ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? { apply(prep([x]), x, a) }

		/// `packed`: what `prep` made of `x`.
		func apply(_ packed: [MLXArray], _ x: MLXArray, _ a: [MLXArray]) -> [MLXArray]? {
			guard bank.stream == .default, x.dtype == .bfloat16,
				let weights = bound ?? lookup(Array(a[1 ... 6])), weights.count == 4
			else { return nil }
			var args = packed
			guard args.count == 2 else { return nil }
			args.append(contentsOf: weights)
			args.append(x)
			args.append(contentsOf: a[7 ..< 10])
			let y = dot(args)
			return y.count == 2 ? y : nil
		}
	}

	static func makeSharedPair(_ bank: Qwen4ExpWideWindow.MatrixBank, rows: Int) -> SharedPair? {
		guard rows % 8 == 0, (24 ... 128).contains(rows), bank.k == 2048, bank.n == 512,
			let base = Qwen4ExpExpertFront.wideGroupedHeader(),
			let packed = bank.plan(rows, p: 1, q: 2) else { return nil }
		let groups = rows == 104 ? 4 : 8
		let p = rows % 16 == 0 ? 2 : 1
		let q = rows == 24 ? 4 : 2
		let header = "#include <metal_simdgroup_matrix>\n#define Q8_GATE_UP 1\n"
			+ (groups == 4 ? "#define Q8_FOUR_GROUPS 1\n" : "") + base
		let kernel = MLXFast.metalKernel(
			name: "qwen4_shared_pair_fragments_\(groups)",
			inputNames: ["x", "sums", "wg", "pg", "wu", "pu", "raw", "w_l", "s_l", "b_l"],
			outputNames: ["y", "yl"], source: Qwen4ExpWideWindow.MatrixBank.dotSource,
			header: header, ensureRowContiguous: true)
		let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
		let tiles = rows / groups + (rows / (8 * p)) * (1024 / (8 * q))
		let dot = kernel.prepare(
			template: [("T", DType.bfloat16), ("PPT2", packs), ("K", 2048), ("N", 1024),
				("W", rows), ("P", p), ("Q", q)],
			grid: (32, groups, tiles), threadGroup: (32, groups, 1),
			outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
		return SharedPair(bank: bank, prep: packed.prep, dot: dot)
	}

	struct Launches {
		var matrix: SharedPair?
		let router: Launch
		let route: Launch
		let shared: Launch
		/// `[y, yl]` with four tokens per weight read; nil: `shared`.
		var sharedFour: Launch?
		/// `[y, yl]` consuming `prep`'s 8-column `sums8` with multi-SG row striping.
		var sharedFourSum8: Launch?
		var prep: Launch
		let proj: Launch
		let rows: Int
		let packetBand: Int
		var paired: (projection: Launch, bank: Coefficients)?
		/// The SG32 / JG128 visiting order override, carried into the coefficient-table launch.
		var bandRun: (band: Int, run: Int)? = nil
		var boundCoefficients: MLXArray?
		var packedRows: (projection: Launch, bank: RowTiles)?
		var boundRows: MLXArray?
		var rangeCheck: Launch?
		/// Tiles of the busy experts on the matrix units, beside the packets.
		var accel: Qwen4ExpAccelFront.Plan?
		/// The tail's own cut into tiles, when it is not the front's.
		var tailRoute: Launch?
		/// All routed experts in one launch, in place of tiles, packets and repair.
		var replay: Qwen4ExpReplayFront.Plan?
		/// The shared expert's open outputs closed by the tail's rows launch; for a caller that hands `open` on to it.
		var closing: Qwen4ExpSettledGateUp.Closing?
	}

	// A lane consumes two Q4 words in each of two gate rows and their
	// corresponding up rows. Place all eight words next to one another.
	// The 32-bit words are copied intact, including the nibble order.
	struct RowTiles {
		private let stream: StreamOrDevice
		private let snapshots: [MLXArray]
		private let entries: [UInt: MLXArray]
		let canShift: Bool

		private static func key(_ w: MLXArray) -> UInt? {
			var id: UInt = 0, ok = false
			guard _mlx_array_constant_cache_identity(&id, &ok, w.ctx) == 0, ok else { return nil }
			return id
		}

		func lookup(_ w: MLXArray) -> MLXArray? {
			guard stream == .default, let id = Self.key(w) else { return nil }
			return entries[id]
		}

		private static let copy = MLXFast.metalKernel(
			name: "qwen4_gf_four_rows", inputNames: ["src"], outputNames: ["dst"],
			source: """
const uint idx=thread_position_in_grid.x;
const uint lane=idx&31u, r=idx>>5, a=r&3u, k=(r>>2)&3u, tile=r>>4;
const uint row=(tile>>8)*1024u+(tile&255u)*2u+(a&1u)+(a>>1)*512u;
const uint2 words=*(const device uint2*)(src+row*256u+k*64u+lane*2u);
const uint unit=(tile*4u+k)*32u+lane;
*(device uint2*)(dst+unit*8u+a*2u)=words;
""", header: "", ensureRowContiguous: true)

		static func pack(_ banks: [[MLXArray]], reusing sample: RowTiles? = nil) throws -> RowTiles? {
			// Keep room for the layer-zero table, its existing 16 GiB reserve,
			// and further model preparation. Shares the storage across widths.
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
			let reserve = min(25 << 30, cap / 3)
			guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
				Memory.activeMemory + banks.count * (256 << 20) + reserve < cap
			else { return nil }
			let launch = copy.prepare(
				template: [], grid: (256 * 1024 * 128, 1, 1), threadGroup: (256, 1, 1),
				outputShapes: [[256, 1024, 256]], outputDTypes: [.uint32])
			var entries = [UInt: MLXArray](), snapshots = [MLXArray]()
			var canShift = true
			for bank in banks {
				guard bank.count == 12 else { return nil }
				let w = bank[9]
				guard w.dtype == .uint32, w.shape == [256, 1024, 256], let id = key(w)
				else { return nil }
				if canShift {
					let bounded = all(MLX.abs(bank[10]) .< Float(0x1p100))
					try checkedEval(bounded)
					canShift = bounded.item(Bool.self)
				}
				if entries[id] != nil { continue }
				var context = mlx_array_new()
				guard mlx_array_set(&context, w.ctx) == 0 else {
					mlx_array_free(context)
					return nil
				}
				snapshots.append(MLXArray(context))
				if let prior = sample?.lookup(w) {
					entries[id] = prior
				} else {
					guard Memory.activeMemory + (256 << 20) + reserve < cap else { return nil }
					let result = launch([w])
					guard result.count == 1, result[0].shape == w.shape else { return nil }
					try checkedEval(result[0])
					entries[id] = result[0]
				}
			}
			return RowTiles(stream: .default, snapshots: snapshots, entries: entries, canShift: canShift)
		}
	}

	/// The four scale/bias pairs consumed at one position of a packet tile,
	/// in gate0, gate1, up0, up1 order. The original nibbles stay in place.
	/// Cache only constant descriptors and keep independent context snapshots.
	struct Coefficients {
		struct Key: Hashable {
			let scale: UInt
			let bias: UInt
		}
		private let stream: StreamOrDevice
		private let snapshots: [MLXArray]
		private let entries: [Key: MLXArray]

		private static func key(_ scale: MLXArray, _ bias: MLXArray) -> Key? {
			var s: UInt = 0, b: UInt = 0, ok = false
			guard _mlx_array_constant_cache_identity(&s, &ok, scale.ctx) == 0, ok,
				_mlx_array_constant_cache_identity(&b, &ok, bias.ctx) == 0, ok
			else { return nil }
			return Key(scale: s, bias: b)
		}

		func lookup(_ scale: MLXArray, _ bias: MLXArray) -> MLXArray? {
			guard stream == .default, let id = Self.key(scale, bias) else { return nil }
			return entries[id]
		}

		/// One 128-byte strip covers all affine parameters for an 8x256
		/// Q8 weight tile. Reuse it across verify widths on the same stream.
		static func packQ8(
			_ all: [(QuantizedLinear, MLXArray)], k: Int, n: Int
		) throws -> Coefficients? {
			guard k == 2048, n == 12_352 || n == 8192, !all.isEmpty, all.count <= 64,
				Device.defaultDevice().deviceType == .gpu else { return nil }
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
			guard Memory.activeMemory + (all.count + 4) * n * (k / 64) * 4 <= cap / 10 * 8 else { return nil }
			let stream = StreamOrDevice.default
			var entries = [Key: MLXArray]()
			var snapshots = [MLXArray]()
			for (q, bias) in all {
				let scale = q.scales
				guard q.bits == 8, q.groupSize == 64, q.mode == .affine,
					scale.shape == [n, k / 64], bias.shape == scale.shape,
					scale.dtype == .bfloat16, bias.dtype == .bfloat16,
					let id = key(scale, bias) else { return nil }
				if entries[id] != nil { continue }
				for source in [scale, bias] {
					var context = mlx_array_new()
					guard mlx_array_set(&context, source.ctx) == 0 else {
						mlx_array_free(context)
						return nil
					}
					snapshots.append(MLXArray(context))
				}
				let table = stacked([scale, bias], axis: -1)
					.view(dtype: .uint32).reshaped(n / 8, 8, k / 256, 4)
					.transposed(0, 2, 1, 3).contiguous()
				try checkedEval(table)
				entries[id] = table
			}
			return Coefficients(stream: stream, snapshots: snapshots, entries: entries)
		}

		static func pack(_ banks: [[MLXArray]], reusing sample: Coefficients? = nil) throws -> Coefficients? {
			// 32 MiB per layer, shared by all widths. Reserve room for temporaries.
			let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
			guard !banks.isEmpty, banks.count <= 64, Device.defaultDevice().deviceType == .gpu,
				Memory.activeMemory + (banks.count + 8) * (32 << 20) <= cap / 10 * 8
			else { return nil }
			let stream = StreamOrDevice.default
			var entries: [Key: MLXArray] = [:]
			var snapshots = [MLXArray]()
			for bank in banks {
				guard bank.count == 12 else { return nil }
				let scale = bank[10], bias = bank[11]
				guard scale.shape == [256, 1024, 32], bias.shape == scale.shape,
					scale.dtype == .bfloat16, bias.dtype == .bfloat16,
					let id = key(scale, bias) else { return nil }
				if entries[id] != nil { continue }
				for source in [scale, bias] {
					var context = mlx_array_new()
					guard mlx_array_set(&context, source.ctx) == 0 else {
						mlx_array_free(context)
						return nil
					}
					snapshots.append(MLXArray(context))
				}
				if let packed = sample?.lookup(scale, bias) {
					entries[id] = packed
					continue
				}
				// [expert, gate/up, row pair, row in pair, K strip, group, scale/bias]
				let packed = stacked([scale, bias], axis: -1)
					.reshaped([256, 2, 256, 2, 4, 8, 2])
					.transposed(0, 2, 4, 5, 1, 3, 6).contiguous()
				try checkedEval(packed)
				entries[id] = packed
			}
			return Coefficients(stream: stream, snapshots: snapshots, entries: entries)
		}
	}

	private static let lock = NSLock()
	nonisolated(unsafe) private static var selected = [Int: Launches]()

	/// The grouped launches serving `rows` rows, if selected at load.
	static func served(rows: Int) -> Launches? { lock.withLock { selected[rows] } }

	static func drop(rows: Int) -> Bool { lock.withLock { selected.removeValue(forKey: rows) != nil } }

	/// Beside `accel`: a cut of its own for the tail, or nil for the front's.
	static func setTailRoute(_ route: Launch?, rows: Int) {
		lock.withLock { if selected[rows]?.accel != nil { selected[rows]?.tailRoute = route } }
	}

	/// Back to the packets alone. True if that changed anything.
	static func dropAccel(rows: Int) -> Bool {
		lock.withLock {
			guard selected[rows]?.accel != nil else { return false }
			selected[rows]?.accel = nil
			selected[rows]?.tailRoute = nil
			selected[rows]?.replay = nil
			return true
		}
	}

	private static let routerKernel: MLXFast.MLXFastKernel? = {
		guard let route = Qwen4ExpExpertFront.wideScalarRouteSource(),
			let header = Qwen4ExpExpertFront.wideLanesHeader()
		else { return nil }
		return MLXFast.metalKernel(
			name: "qwen4_wide_group_front_router",
			inputNames: ["logits"], outputNames: ["ids_out", "scores_out"],
			source: """
const uint b_idx = threadgroup_position_in_grid.y;
const uint sg = 0;
const uint lane = thread_index_in_simdgroup;
const int t = 0;
const int k = 0;
\(route)
""",
			header: header, ensureRowContiguous: true)
	}()

	// Interpret each unsigned nibble as a half subnormal, i.e. n * 2^-24,
	// then put the missing power of two in the FP32 affine scale. For inputs
	// with exponent -93...108 all nonzero partial dots are at least 2^-100
	// before the shift, and 16 products with n <= 15 cannot overflow. Zero
	// inputs need no special handling. This flag stays on the GPU.
	private static let rangeKernel = MLXFast.metalKernel(
		name: "qwen4_gf_fraction_range", inputNames: ["x"], outputNames: ["flag"],
		source: """
const uint id = thread_position_in_grid.x;
ushort4 hi = ushort4(0);
for (uint i = id; i < uint(W) * 512u; i += 1024u) {
  const ushort4 mag = ((const device ushort4*)x)[i] & ushort4(0x7fffu);
  const ushort4 delta = ushort4(mag - ushort4(34u << 7));
  hi = max(hi, select(delta, ushort4(0), mag == ushort4(0)));
}
const bool bad = simd_any(any(hi >= ushort4(202u << 7)));
threadgroup uint stat[32];
if ((id & 31u) == 0u) stat[id >> 5u] = uint(bad);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (id < 32u) {
  const bool anyBad = simd_any(stat[id] != 0u);
  if (id == 0u) flag[0] = uchar(anyBad);
}
""", header: "using namespace metal;\n", ensureRowContiguous: true)

	private static let prepKernel = MLXFast.metalKernel(
		name: "qwen4_wide_group_front_prep", inputNames: ["x"], outputNames: ["xs", "sums"],
		source: """
const size_t at = size_t(thread_position_in_grid.y) * 2048u
    + thread_position_in_grid.x * 16u;
float sum = 0.0f;
for (uint h = 0; h < 4u; ++h) {
  const float4 v = float4(as_type<vec<T, 4>>(
      ushort4(*(const device packed_ushort4*)(x + at + h * 4u))));
  sum += v[0] + v[1] + v[2] + v[3];
  *(device packed_ushort4*)(xs + at + h * 4u) = packed_ushort4(as_type<ushort4>(
      vec<T, 4>(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f))));
}
sums[thread_position_in_grid.y * 128u + thread_position_in_grid.x] = sum;
""", header: "using namespace metal;\n", ensureRowContiguous: true)

	private static let prepSum8Kernel = MLXFast.metalKernel(
		name: "qwen4_wide_group_front_prep_sum8", inputNames: ["x"], outputNames: ["xs", "sums", "sums8"],
		source: """
const size_t at = size_t(thread_position_in_grid.y) * 2048u
    + thread_position_in_grid.x * 16u;
float sum = 0.0f, s8_0 = 0.0f, s8_1 = 0.0f;
for (uint h = 0; h < 4u; ++h) {
  const float4 v = float4(as_type<vec<T, 4>>(
      ushort4(*(const device packed_ushort4*)(x + at + h * 4u))));
  sum += v[0] + v[1] + v[2] + v[3];
  if (h < 2u) {
    s8_0 += v[0]; s8_0 += v[1]; s8_0 += v[2]; s8_0 += v[3];
  } else {
    s8_1 += v[0]; s8_1 += v[1]; s8_1 += v[2]; s8_1 += v[3];
  }
  *(device packed_ushort4*)(xs + at + h * 4u) = packed_ushort4(as_type<ushort4>(
      vec<T, 4>(float4(v[0], v[1] / 16.0f, v[2] / 256.0f, v[3] / 4096.0f))));
}
sums[thread_position_in_grid.y * 128u + thread_position_in_grid.x] = sum;
const size_t s8i = size_t(thread_position_in_grid.y) * 256u
    + size_t(thread_position_in_grid.x) * 2u;
sums8[s8i] = s8_0;
sums8[s8i + 1u] = s8_1;
""", header: "using namespace metal;\n", ensureRowContiguous: true)

	static func launches(
		rows: Int, shared: Launch, packetBand: Int = 0, coefficients: Coefficients? = nil,
		vectorPairs: Bool = false, tiledRows: Bool = false, fraction: Bool = false,
		bandRun: (band: Int, run: Int)? = nil, vectorShape: (sg: Int, jobs: Int, band: Int)? = nil, words: Int = 0
	) -> Launches? {
		guard enabled, rows % 4 == 0, (16 ... 128).contains(rows),
			let routerKernel, let base = Qwen4ExpExpertFront.wideGroupedHeader()
		else { return nil }
		// `words`, from 133958f7 (akki). Bit 0: eight activations of a slot in one aligned read; at 104 rows a lane keeps both of its reads
		// in registers. Bit 1: at 128 rows two neighbouring packets, often of the same expert, share a threadgroup.
		// Bit 2, from 32cabb39 (akki), on top of both: a lane keeps the output it ends with in front, so that the sums need no choice there.
		guard words == 0 || (vectorPairs && !tiledRows && !fraction && (rows == 104 || rows == 128)), words & 4 == 0 || words == 7 else { return nil }
		let header = (words & 1 != 0 ? "#define GF_WORDS 1\n" + (rows == 104 ? "#define GF_BOTH_WORDS 1\n" : "") : "")
			+ base + "\n" + Qwen4ExpLaneSums.header + "\n" + packetHeader
		let tall = rows > 32
		// Assign adjacent gate/up row pairs to independent SIMD groups.
		// Keep the job loop for long windows: there are no empty tail packets
		// unless the route produces fewer packets than the stride.
		let compact = rows <= 32 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_COMPACT")
		let tiled = (tall || compact) && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_TILED")
		let grouped = packetBand != 0
		if grouped {
			guard tiled, rows >= 24, packetBand == 8 || (tall && packetBand == 16) else { return nil }
		}
		let sg = grouped ? packetBand : (tiled ? (rows > 64 ? 32 : 16) : 1)
		let baseJobs = compact ? 3 * rows : (tiled ? min(rows > 96 ? 128 : 112, 2 * rows) : 2 * rows)
		let stride = grouped ? (tall ? (sg == 8 ? 256 : 128) : 96) : baseJobs
		// Four adjacent tiles cover many unrelated rows before a neighboring
		// packet of the same expert is visited. Keep the stripe narrow and
		// interleave more packets while those same rows are still resident.
		// `bandRun`: another order for the SG32 / JG128 tiled launch. Each
		// (packet, tile) is still visited once by one SIMD group: same bits.
		if bandRun != nil {
			guard !grouped, sg == 32, stride == 128 else { return nil }
		}
		let band = bandRun?.band ?? (grouped ? (tall ? (sg == 8 ? 128 : 64) : 32) : (sg == 32 && stride == 128 ? 32 : 1))
		let runLength = bandRun?.run ?? (grouped ? (tall ? 1 : 2) : 4)
		guard stride % band == 0, (256 / sg) % runLength == 0 else { return nil }
		let projText: String
		if tall || compact {
			guard let text = Qwen4ExpWideGroupTail.tallSource(
				projSource, count: "tiles", z: "z", shortSlots: compact) else { return nil }
			projText = text
		} else {
			projText = projSource
		}
		let route = Qwen4ExpWideGroupTail.routeLaunch(rows: rows, name: "qwen4_wide_group_front_route")
		let proj = MLXFast.metalKernel(
			name: "qwen4_wide_group_front_packets" + (compact ? "_compact" : tiled ? "_tiled" : tall ? "_tall" : ""),
			inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"],
			outputNames: ["yr"], source: projText, header: header, ensureRowContiguous: true)
		var plan = Launches(
			router: routerKernel.prepare(
				template: [("T", DType.bfloat16)],
				grid: (32, rows, 1), threadGroup: (32, 1, 1),
				outputShapes: [[rows, 8], [rows, 8]], outputDTypes: [.uint32, .bfloat16]),
			route: route,
			shared: shared,
			sharedFour: sharedFourLaunch(rows: rows, header: header),
			sharedFourSum8: nil,
			prep: prepKernel.prepare(
				template: [("T", DType.bfloat16)],
				grid: (128, rows, 1), threadGroup: (128, 1, 1),
				outputShapes: [[1, rows, 2048], [rows, 128]],
				outputDTypes: [.bfloat16, .float32]),
			proj: proj.prepare(
				template: [("T", DType.bfloat16), ("SG", sg), ("JG", stride),
						   ("BAND", band), ("TILE_RUN", runLength)],
				grid: (32, sg, (256 / sg) * (tall || compact ? stride : 256)), threadGroup: (32, sg, 1),
				outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]),
			rows: rows, packetBand: packetBand)
		plan.bandRun = bandRun
		guard !fraction || tiledRows, (!tiledRows || vectorPairs),
			!vectorPairs || ((rows == 24 || rows >= 96) && tiled && coefficients != nil),
			vectorShape.map({ vectorPairs && rows >= 96 && $0.jobs % $0.band == 0
				&& $0.sg > 0 && 256 % $0.sg == 0 }) ?? true
		else { return nil }
		if let coefficients {
			let scalar = """
const uint g = row * 32u + (lane >> 2) + (k >> 6);
      const float sc = float(s_r[g]), bi = float(b_r[g]);
"""
			let pair = """
const uint tile_id = (base >> 10) * 256u + (out_row >> 1);
const uint word = (tile_id * 4u + (k >> 9)) * 32u + (lane & ~3u) + a;
const uint bits = *(const device uint*)(s_r + 2u * word);
const float2 coeff = float2(as_type<vec<T, 2>>(bits));
const float sc = coeff.x, bi = coeff.y;
"""
			guard header.components(separatedBy: scalar).count == 2 else { return nil }
			let packedHeader: String
			if vectorPairs {
				// Each K strip has eight groups, each with four interleaved
				// BF16 (scale,bias) pairs. Read the four pairs together
				// before the weight loop and reuse the vector at the end.
				let marker = "uint2 pw[4];"
				guard header.components(separatedBy: marker).count == 2 else { return nil }
				let early = """
const uint tile_id = (base >> 10) * 256u + (out_row >> 1);
const uint vec_id = tile_id * 32u + (k >> 9) * 8u + (lane >> 2);
uint4 params = *(const device uint4*)(s_r + 8u * vec_id);
#if defined(GF_TURN)
params = side != 0u ? params.zwxy : params;
#endif
uint2 pw[4];
"""
				let late = """
const float2 coeff = float2(as_type<vec<T, 2>>(params[a]));
const float sc = coeff.x, bi = coeff.y;
"""
				packedHeader = header.replacingOccurrences(of: marker, with: early)
					.replacingOccurrences(of: scalar, with: late)
			} else {
				packedHeader = header.replacingOccurrences(of: scalar, with: pair)
			}
			var packedText = projText
			if words & 2 != 0 {
				let place = "p * 256u + v * uint(SG) + simdgroup_index_in_threadgroup"
				guard rows == 128, let shape = vectorShape, shape.sg == 32, shape.jobs == 128,
					packedText.components(separatedBy: place).count == 2 else { return nil }
				packedText = packedText.replacingOccurrences(
					of: place,
					with: "((p & ~1u) + simdgroup_index_in_threadgroup / 16u) * 256u + v * 32u + (p & 1u) * 16u + simdgroup_index_in_threadgroup % 16u")
			}
			let grouped = MLXFast.metalKernel(
				name: "qwen4_wide_group_front_pair_coeff_" + (words == 0 ? "" : "words\(words)_\(rows)_") + (fraction ? "fraction_" : "") + (tiledRows ? "four_rows" : (vectorPairs ? "vector" : (compact ? "compact" : "tiled"))),
				inputNames: ["xs", "sums", "w_r", "s_r", "b_r", "jobs", "slots", "job_count"]
					+ (fraction ? ["raw", "outside"] : []),
				outputNames: ["yr"], source: packedText,
				header: (fraction ? "#define GF_FRAC 1\n" : "")
					+ (tiledRows ? "#define GF_FOUR_ROWS 1\n" : "") + (words & 4 != 0 ? "#define GF_TURN 1\n" : "") + packedHeader,
				ensureRowContiguous: true)
			// The compact 24-row loop uses a single band of 64 packets.
			// Later passes advance by 64 until the route list is exhausted.
			// Long windows keep nine bands of 32 packets.
			let groups = vectorPairs ? (vectorShape?.sg ?? 16) : sg
			let jobs = vectorPairs ? (vectorShape?.jobs ?? (rows == 24 ? 64 : 288)) : stride
			let packetWidth = vectorPairs ? (vectorShape?.band ?? (rows == 24 ? 64 : 32)) : band
			plan.paired = (grouped.prepare(
				template: [("T", DType.bfloat16), ("SG", groups), ("JG", jobs),
						   ("BAND", packetWidth), ("TILE_RUN", vectorPairs ? 1 : runLength)],
				grid: (32, groups, (256 / groups) * (tall || compact ? jobs : 256)),
				threadGroup: (32, groups, 1),
				outputShapes: [[8 * rows, 512]], outputDTypes: [.bfloat16]), coefficients)
		}
		return plan
	}

	/// The stock front's inputs: `x, w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l,
	/// b_l, w_r, s_r, b_r, logits`. Returns `[y, yl, yr, ids, scores]`.
	static func run(_ l: Launches, _ a: [MLXArray]) -> [MLXArray]? {
		runWithPackets(l, a)?.outputs
	}
	/// Every output formed, whatever `l.closing` could leave open.
	static func runWithPackets(_ l: Launches, _ a: [MLXArray]) -> (outputs: [MLXArray], packets: [MLXArray], routed: Qwen4ExpAccelFront.Routed?)? {
		var whole = l, open: Qwen4ExpSettledGateUp.Open?
		whole.closing = nil
		return runWithPackets(whole, a, open: &open)
	}

	/// `run` plus its expert packets, which the grouped tail of the same width
	/// accepts: both cut them from the same ids with the same source. `routed`:
	/// the cut into tiles for the tail, when the front made one.
	static func runWithPackets(
		_ l: Launches, _ a: [MLXArray], open: inout Qwen4ExpSettledGateUp.Open?
	) -> (outputs: [MLXArray], packets: [MLXArray], routed: Qwen4ExpAccelFront.Routed?)? {
		guard a.count == 14 else { return nil }
		let x = a[0], w_r = a[10], s_r = a[11], b_r = a[12], logits = a[13]
		guard x.shape == [1, l.rows, 2048], x.dtype == .bfloat16,
			logits.size == l.rows * 256, logits.dtype == .bfloat16
		else { return nil }
		if let replay = l.replay, let bank = replay.bank(w_r, s_r, b_r), let out = runReplay(l, replay, bank, a, open: &open) { return out }
		open = nil
		/// `x`, read only once `ready` is there. `depends` runs on the stream of the operation that made its input. The input of a
		/// compiled trace was made by none, so it would go to the C++ thread's own default stream, and every layer would wait for
		/// one stream after the other (0.45 ms). A reshape puts it on this stream.
		func after(_ ready: [MLXArray]) -> MLXArray {
			depends(input: x.reshaped([l.rows, 2048]).reshaped([1, l.rows, 2048]), dependencies: ready)
		}
		// With the matrix units the slots are cut twice: all into packets for the tail, and here those without a tile.
		let table = l.accel?.table(w_r, s_r, b_r)
		let place = l.matrix != nil && !sharedLate && (table != nil || sharedPlaceAll) ? sharedPlace(rows: l.rows) : .graph
		// The shared expert's activations, ready for its product.
		var ready = [MLXArray](), scoresInput = logits
		if place == .router, let matrix = l.matrix {
			ready = matrix.prep([after([logits])])
			guard ready.count == 2 else { return nil }
			scoresInput = depends(input: logits, dependencies: [ready[0]])
		}
		let rs = l.router([scoresInput])
		guard rs.count == 2 else { return nil }
		let ids = rs[0], scores = rs[1]
		var routed: Qwen4ExpAccelFront.Routed?, tailRouted: Qwen4ExpAccelFront.Routed?
		func cut(_ ids: MLXArray) -> [MLXArray] {
			guard let accel = l.accel, table != nil else { return l.route([ids]) }
			routed = accel.routed(ids)
			if let route = l.tailRoute {
				// Beside the front's: what comes next waits for both, so the second one adds no barrier of its own.
				guard let own = routed, let other = Qwen4ExpAccelFront.routed(route, ids) else { return [] }
				routed?.all[0] = depends(input: own.all[0], dependencies: [other.place])
				routed?.place = depends(input: own.place, dependencies: [other.place])
				tailRouted = other
			}
			return routed?.all ?? []
		}
		let fourSum8 = l.sharedFourSum8
		let four = l.sharedFour
		var shared = [MLXArray]()
		let scaled: [MLXArray]
		let packets: [MLXArray]
		if let matrix = l.matrix {
			if place == .router {
				// router, prep, the product; then the route.
				scaled = l.prep([after([ids])])
				guard scaled.count == 2,
					let output = matrix.apply(depends(inputs: ready, dependencies: [scaled[0]]), x, a)
				else { return nil }
				shared = output
				packets = cut(depends(input: ids, dependencies: [output[0]]))
				guard packets.count == 3 else { return nil }
			} else {
				if place == .graph, !sharedLate {
					guard let output = matrix.apply(x, a) else { return nil }
					shared = output
				}
				packets = cut(ids)
				guard packets.count == 3 else { return nil }
				scaled = l.prep([x])
				guard scaled.count == 2 else { return nil }
				if place == .tiles || place == .finish {
					ready = matrix.prep([after([packets[0]])])
					guard ready.count == 2 else { return nil }
				}
			}
			if shared.isEmpty, place == .graph, routed == nil {
				let late = after([packets[0], scaled[0]])
				guard let output = matrix.apply(late, a) else { return nil }
				shared = output
			}
		} else if let fourSum8 {
			scaled = l.prep([x])
			guard scaled.count == 3 else { return nil }
			if !sharedLate {
				shared = fourSum8([x, scaled[2]] + a[1 ..< 10])
				guard shared.count == 2 else { return nil }
			}
			packets = cut(ids)
			guard packets.count == 3 else { return nil }
			if shared.isEmpty, routed == nil {
				let late = after([packets[0], scaled[0]])
				shared = fourSum8([late, scaled[2]] + a[1 ..< 10])
				guard shared.count == 2 else { return nil }
			}
		} else {
			if four == nil || !sharedLate {
				shared = four.map { $0(Array(a[0 ..< 10])) } ?? l.shared(a)
				guard shared.count == (four == nil ? 5 : 2) else { return nil }
			}
			packets = cut(ids)
			guard packets.count == 3 else { return nil }
			scaled = l.prep([x])
			guard scaled.count == 2 else { return nil }
			if shared.isEmpty, routed == nil, let four {
				let late = after([packets[0], scaled[0]])
				shared = four([late] + a[1 ..< 10])
				guard shared.count == 2 else { return nil }
			}
		}
		// Issue the range test with the initial row work. The packets still
		// depend on its answer when they need the unrounded input.
		let outside: [MLXArray]
		if let check = l.rangeCheck {
			let r = check([x])
			guard r.count == 1 else { return nil }
			outside = r
		} else {
			outside = []
		}
		let p: [MLXArray]
		var own = packets
		var tiles = [MLXArray]()
		if let accel = l.accel, let table, let routed {
			// The product reads what `prep` writes beside the rows, so the barrier before the tiles is before the product too.
			func product(_ rows: MLXArray) -> MLXArray? {
				if let matrix = l.matrix, let settled = matrix.settled {
					guard let output = settled.apply(after([rows]), a, bound: matrix.settledBound) else { return nil }
					shared = output
					return output[0]
				}
				guard let matrix = l.matrix, let output = matrix.apply(matrix.prep([after([rows])]), x, a) else { return nil }
				shared = output
				return output[0]
			}
			guard let t = accel.tiles(
				x, after: [scaled[0]] + ready.prefix(1) + outside, w: w_r, routed, table, exact: [scaled[0], scaled[1], s_r, b_r],
				first: place == .first ? product : nil)
			else { return nil }
			(tiles, own) = (t.done, t.left)
		} else if !ready.isEmpty, place != .router {
			own[0] = depends(input: own[0], dependencies: [ready[0]])
		}
		if let paired = l.paired, let table = l.boundCoefficients ?? paired.bank.lookup(s_r, b_r) {
			if let rows = l.packedRows, let w = l.boundRows ?? rows.bank.lookup(w_r) {
				var inputs = [scaled[0], scaled[1], w, table, b_r, own[0], own[1], own[2]]
				if let out = outside.first {
					inputs += [x, out]
				}
				p = rows.projection(inputs)
			} else {
				p = paired.projection([scaled[0], scaled[1], w_r, table, b_r, own[0], own[1], own[2]])
			}
		} else {
			p = l.proj([scaled[0], scaled[1], w_r, s_r, b_r, own[0], own[1], own[2]])
		}
		guard p.count == 1 else { return nil }
		var yr = p[0]
		if shared.isEmpty, place != .finish {
			// Beside the tiles and the packets, as the last of them: `yr` lets `finish` start only after it.
			let late = after([yr])
			if let matrix = l.matrix, place == .tiles {
				shared = matrix.apply(depends(inputs: ready, dependencies: [yr]), x, a) ?? []
			} else if let matrix = l.matrix {
				shared = matrix.apply(late, a) ?? []
			} else if let fourSum8 {
				shared = fourSum8([late, scaled[2]] + a[1 ..< 10])
			} else if let four {
				shared = four([late] + a[1 ..< 10])
			}
			guard shared.count == 2 else { return nil }
			yr = depends(input: yr, dependencies: [shared[0]])
		}
		var tail = tailRouted ?? routed
		if let accel = l.accel, let routed, let launch = accel.closing?.joined, let place = tail?.place {
			// The tail's rows pass with it.
			let out = launch([routed.place, yr] + tiles + [place])
			guard out.count == 4 else { return nil }
			yr = out[0]
			tail?.prepared = Array(out[1...])
		} else if let accel = l.accel, let routed {
			guard let joined = accel.join(tiles, packed: yr, scaled: Array(scaled[0 ..< 2]), bank: [w_r, s_r, b_r], routed)
			else { return nil }
			yr = joined
		}
		if shared.isEmpty, let matrix = l.matrix {
			shared = matrix.apply(depends(inputs: ready, dependencies: [yr]), x, a) ?? []
			guard shared.count == 2 else { return nil }
			yr = depends(input: yr, dependencies: [shared[0]])
		}
		return ([shared[0], shared[1], yr, ids, scores], tailRouted?.all ?? packets, tail)
	}

	/// The front with `Qwen4ExpReplayFront`: router; route, prep and the tail's own cut; the shared expert's product and the one launch of the routed
	/// experts. Of the present front only what others read stays: the router's ids and scores, the shared expert's two outputs, and the tail's cut with its
	/// packets. nil: something is missing, and the present front runs.
	private static func runReplay(
		_ l: Launches, _ replay: Qwen4ExpReplayFront.Plan, _ bank: Qwen4ExpReplayFront.Bank, _ a: [MLXArray], open: inout Qwen4ExpSettledGateUp.Open?
	) -> (outputs: [MLXArray], packets: [MLXArray], routed: Qwen4ExpAccelFront.Routed?)? {
		guard let matrix = l.matrix, l.accel != nil, !sharedLate else { return nil }
		let x = a[0]
		func after(_ ready: [MLXArray]) -> MLXArray {  // as in `runWithPackets`
			depends(input: x.reshaped([l.rows, 2048]).reshaped([1, l.rows, 2048]), dependencies: ready)
		}
		// `Qwen4ExpLaunchOrder.router`: what needs `x` alone, `prep` and the shared expert's rows. 0: beside the route; 1: beside the router's choice, behind it;
		// 2: beside the router's product, behind it; 3: beside the product, no order given.
		// 4 and 5: as 2, and the shared expert's gate and up beside the router's choice (4) or beside the route (5), not behind the routed experts.
		let order = Qwen4ExpLaunchOrder.router
		let logits = a[13], shape = logits.shape
		func behindLogits(_ ready: [MLXArray]) -> MLXArray { depends(input: logits.reshaped([-1]).reshaped(shape), dependencies: ready) }
		var early: (scaled: [MLXArray], packed: [MLXArray])?
		func makeEarly(_ behind: MLXArray?) -> Bool {
			guard replaySharedLast, let settled = matrix.settled else { return false }
			let scaled = replay.prep([behind.map { after([$0]) } ?? x])
			guard scaled.count == 3, let packed = settled.prep(after([scaled[0]])), !packed.isEmpty else { return false }
			early = (scaled, packed); return true
		}
		var rs: [MLXArray]
		switch order {
		case 1:
			rs = l.router([logits])
			guard rs.count == 2, makeEarly(rs[0]), let early else { return nil }
			rs[0] = depends(input: rs[0], dependencies: [early.scaled[0], early.packed[0]])
		case 2, 4, 5:
			guard makeEarly(logits), let early else { return nil }
			rs = l.router([behindLogits([early.scaled[0], early.packed[0]])])
		case 3:
			guard makeEarly(nil), let early else { return nil }
			rs = l.router([behindLogits([early.scaled[0], early.packed[0]])])
		default:
			rs = l.router([logits])
		}
		guard rs.count == 2 else { return nil }
		let late = replaySharedLast && matrix.settled != nil, cutLate = replayCutLate && late && early != nil
		var cutFirst: Qwen4ExpAccelFront.Routed?
		if replay.joint == nil && !cutLate {
			guard let cut = Qwen4ExpAccelFront.routed(l.tailRoute ?? replay.tail, rs[0]) else { return nil }
			cutFirst = cut
		}
		// The choice keeps a SIMD group a row busy and the route eight in all, so most cores have room for this product. Its rows are packed beside the
		// router's product: it reads nothing that these two write, and needs no barrier of its own.
		var aside: [MLXArray]?
		func besideThem(_ made: MLXArray) -> MLXArray? {
			guard let settled = matrix.settled, let early,
				let output = settled.apply(ready: depends(inputs: early.packed, dependencies: [made]), a, bound: matrix.settledBound), output.count == 2 else { return nil }
			aside = output
			return depends(input: made, dependencies: [output[0]])
		}
		if order == 4, cutLate {
			guard let ids = besideThem(rs[0]) else { return nil }
			rs[0] = ids
		}
		var route: [MLXArray]
		if let joint = replay.joint {
			let both = joint([rs[0]])
			guard both.count == 13 else { return nil }
			route = Array(both.prefix(3))
			cutFirst = Qwen4ExpAccelFront.Routed(
				all: Array(both[3 ..< 6]), left: Array(both[6 ..< 9]), tiles32: both[9],
				tiles16: both[10], count: both[11], place: both[12])
		} else { route = replay.route([rs[0]]) }
		if order == 5, cutLate, route.count == 3 {
			guard let places = besideThem(route[0]) else { return nil }
			route[0] = places
		}
		let scaled = early?.scaled ?? replay.prep([x])
		guard route.count == 3, scaled.count == 3 else { return nil }
		// One barrier each: route, the tail's cut, prep and the packing of the shared expert's activations side by side; then its product and `tiles`.
		// MLX places a launch by its longest way to the output, so without the dependency `prep` would come beside the product, and `tiles` behind both.
		let ids: MLXArray = replay.joint == nil ? (cutFirst.map { depends(input: route[0], dependencies: [$0.place]) } ?? route[0]) : route[0]
		let cut = (ids, route[1], route[2])  // `early`: it stands behind both already
		var frags = cut.0, ready = [MLXArray](), shared = [MLXArray]()
		let first = !late && sharedPlace(rows: l.rows) == .first
		if late, let settled = matrix.settled {
			guard let packed = early?.packed ?? settled.prep(after([cut.0, scaled[0]])) else { return nil }
			ready = packed
			frags = depends(input: frags, dependencies: [ready[0]])
		} else if first {
			if let settled = matrix.settled {
				// Its rows are packed beside the route; the product reads them, so it is behind the same barrier as below.
				guard let output = settled.apply(after([cut.0, scaled[0]]), a, bound: matrix.settledBound), output.count == 2 else { return nil }
				shared = output
			} else {
				guard let output = matrix.apply(matrix.prep([after([cut.0, scaled[0]])]), x, a) else { return nil }
				shared = output
			}
			frags = depends(input: frags, dependencies: [shared[0]])
		} else {
			ready = matrix.prep([after([cut.0, scaled[0]])])
			guard ready.count == 2 else { return nil }
			frags = depends(input: frags, dependencies: [ready[0]])
		}
		guard var yr = replay.rowsOut(scaled, x: x, bank, frags, cut.1, cut.2) else { return nil }
		// `cutLate`: the cut stands behind `tiles` in the order and shares its barrier; the shared expert's product comes behind the cut.
		guard let tail = cutFirst ?? Qwen4ExpAccelFront.routed(l.tailRoute ?? replay.tail, depends(input: rs[0], dependencies: [yr])) else { return nil }
		if let aside {
			shared = aside
			yr = depends(input: yr, dependencies: [tail.place])
		} else if late, let settled = matrix.settled {
			let behind: [MLXArray] = cutLate && replay.joint == nil ? [tail.place] : [yr]
			let before = depends(inputs: ready, dependencies: behind)
			if let closing = l.closing, let table = matrix.settledBound ?? settled.table(a[1], a[2], a[3]), let y = closing.open(ready: before, a, table: table) {
				open = y.open
				shared = [y.open.values, y.logits]
			} else {
				guard let output = settled.apply(ready: before, a, bound: matrix.settledBound), output.count == 2 else { return nil }
				shared = output
			}
			yr = depends(input: yr, dependencies: [shared[0]])
		} else if !first {
			guard let output = matrix.apply(depends(inputs: ready, dependencies: [yr]), x, a) else { return nil }
			shared = output
			yr = depends(input: yr, dependencies: [output[0]])
		}
		Qwen4ExpServedLog.note(.front, "replay, one launch", (2048, 1024, l.rows))
		return ([shared[0], shared[1], yr, rs[0], rs[1]], tail.all, tail)
	}

	// MARK: - Load-time selection

	/// Bit-check each shape against the stock wide front `stock` on three
	/// layers' real banks (every output, edge routes included), then race the
	/// exact shapes on cold banks. Selects the fastest, if it beats the stock.
	static func prepare(
		_ blocks: [Qwen35SparseMoeBlock], rows: Int, resident: inout Coefficients?,
		rowTiles: inout RowTiles?, accelTables: inout Qwen4ExpAccelFront.Tables?,
		sharedBank: Qwen4ExpWideWindow.MatrixBank? = nil,
		stock: ([MLXArray]) -> [MLXArray]
	) {
		_ = drop(rows: rows)
		guard enabled, blocks.count >= 3 else { return }
		let picks = [blocks[0], blocks[blocks.count / 2], blocks[blocks.count - 1]]
		let banks = picks.compactMap { bankInputs($0) }
		guard banks.count == 3 else {
			report(rows, "off: banks unavailable"); return
		}
		guard let shared = Qwen4ExpExpertFront.wideSharedLaunch(rows: rows) else {
			report(rows, "off: shared launch unavailable"); return
		}
		guard var l = launches(rows: rows, shared: shared) else {
			report(rows, "off: launches unavailable"); return
		}
		if l.sharedFour != nil {
			let same = (try? withError { _ in try matches(l, stock, banks, rows: rows) }) ?? false
			report(rows, "shared expert, four tokens per read: \(same ? "bit-exact" : "MISMATCH, off")")
			if !same { l.sharedFour = nil }
		}
		do {
			guard try withError({ _ in try matches(l, stock, banks, rows: rows) }) else {
				report(rows, "MISMATCH"); return
			}
		} catch {
			report(rows, "error: \(String(describing: error).prefix(300))"); return
		}
		let cases = (0 ..< 3).map { i in
			frontInputs(banks[i], rows: rows, route: .copy, seed: 0x4746_0000 + i)
		}
		if rows >= 24, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_PACKET_BAND") {
			for size in (rows > 32 ? [8, 16] : [8]) {
				guard var candidate = launches(rows: rows, shared: shared, packetBand: size) else { continue }
				candidate.sharedFour = l.sharedFour
				let prior = l
				let faster = (try? withError { _ -> Bool in
					guard try matches(candidate, stock, banks, rows: rows) else { return false }
					return try Qwen4ExpKernelChoice.preferAlternative(
						"wide front packet band sg\(size) rows \(rows)", outputs: 5,
						timeGraphConstruction: false, trials: 14, cutoff: 0.985
					) { alt, i in
						run(alt ? candidate : prior, cases[i]) ?? []
					}
				}) ?? false
				if faster { l = candidate }
			}
		}
		// The SG32 / JG128 tiled front in bands of 128 packets, one tile per run (was band 32,
		// run 4). `DARKBLOOM_QWEN4_WIDE_FRONT_BAND128`: unset HELD (a GPU-confirmed saving of a few
		// percent of a host-timed front call sits inside the cutoff, so the incumbent becomes the
		// challenger and must be faster to stay); `race` a plain race; `force` after the bit
		// check; `0` off. A failed timing sample keeps the incumbent.
		let band128 = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_BAND128"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
		if !["0", "off", "false", "no"].contains(band128 ?? ""),
			var candidate = launches(rows: rows, shared: shared, bandRun: (band: 128, run: 1))
		{
			candidate.sharedFour = l.sharedFour
			let prior = l
			let take = (try? withError { _ -> Bool in
				guard try matches(candidate, stock, banks, rows: rows) else { return false }
				if band128 == "force" { return true }
				let held = band128 != "race"
				var failed = false
				let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
					held ? "held: wide front band128 run1 rows \(rows)" : "wide front band128 run1 rows \(rows)",
					outputs: 5, timeGraphConstruction: false, trials: 14, cutoff: 0.985
				) { alt, i in
					let y = run((held ? !alt : alt) ? candidate : prior, cases[i]) ?? []
					if y.isEmpty { failed = true }
					return y
				}
				if failed { return false }
				return held ? !challengerWins : challengerWins
			}) ?? false
			if take { l = candidate }
			report(rows, "front band 128 / run 1 \(take ? "selected" : "kept incumbent")")
		}
		if let current = l.sharedFour, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_STREAM"),
			let stream = streamedShared(rows: rows)
		{
			var candidate = l
			candidate.sharedFour = stream
			let faster = (try? withError { _ -> Bool in
				guard try matches(candidate, stock, banks, rows: rows) else { return false }
				let inputs = cases.map { Array($0[0 ..< 10]) }
				return try Qwen4ExpKernelChoice.preferAlternative(
					"wide shared stream \(rows)", outputs: 2,
					timeGraphConstruction: false, trials: 24, cutoff: 0.985
				) { alt, i in (alt ? stream : current)(inputs[i]) }
			}) ?? false
			if faster { l = candidate }
		}
		let routedPrep = l.prep
		if sharedSum8Enabled, l.sharedFour != nil {
			for sg in [4, 8] {
				guard let candidate = sum8Variant(l, sg: sg) else { continue }
				let prior = l
				let faster = (try? withError { _ -> Bool in
					guard try matches(candidate, stock, banks, rows: rows) else { return false }
					return try Qwen4ExpKernelChoice.preferAlternative(
						"wide front shared sum8 sg\(sg) rows \(rows)", outputs: 5,
						timeGraphConstruction: false, trials: 12, cutoff: 0.985
					) { alt, i in
						run(alt ? candidate : prior, cases[i]) ?? []
					}
				}) ?? false
				if faster { l = candidate }
			}
		}
		if let sharedBank, let matrix = makeSharedPair(sharedBank, rows: rows) {
			let prior = l
			var trial = prior
			trial.prep = routedPrep
			trial.matrix = matrix
			trial.sharedFourSum8 = nil
			let faster = (try? withError { fault -> Bool in
				guard try matches(trial, stock, banks, rows: rows) else { return false }
				// The traced block reuses its graph and may change its routed
				// projection below. Time only the two results computed here.
				// The check above still covers the whole front on each bank.
				let isolated = (rows == 24 || rows == 104 || rows == 128)
					&& Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_TIME_SHARED")
				let count = isolated ? 2 : 5
				let won = try Qwen4ExpKernelChoice.preferAlternative(
					"wide grouped gate/up fragments \(rows)", outputs: count,
					timeGraphConstruction: !isolated, trials: isolated ? 26 : 16,
					cutoff: isolated ? 0.97 : 0.993
				) { alt, i in
					guard let output = run(alt ? trial : prior, cases[i]) else { return [] }
					return Array(output.prefix(count))
				}
				try fault.check()
				return won
			}) ?? false
			if faster { l = trial }
		}
		let wins = (try? withError { _ in
			try Qwen4ExpKernelChoice.preferAlternative(
				rows <= 32 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_COMPACT")
					? "compact grouped vs stock front \(rows)" : "wide grouped vs stock front \(rows)", outputs: 5,
				timeGraphConstruction: false, trials: 10, cutoff: 0.97
			) { alt, i in
				let y: [MLXArray]? = alt ? run(l, cases[i]) : stock(cases[i])
				return y ?? []
			}
		}) ?? false
		let opening = rows == 24 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_COMPACT")
		if wins, opening || rows >= 96,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_PAIRED_AFFINE")
		{
			var scratch: Coefficients?
			let allowVector = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_VECTOR_PAIRS")
			for vector in allowVector ? [false, true] : [false] {
				do {
					let incumbent = l
					let promoted: (Launch, Coefficients)? = try withError { _ in
						guard let sample = try resident ?? scratch ?? Coefficients.pack(banks),
							banks.allSatisfy({ sample.lookup($0[10], $0[11]) != nil }),
							let pair = launches(
								rows: rows, shared: shared, packetBand: incumbent.packetBand,
								coefficients: sample, vectorPairs: vector, bandRun: incumbent.bandRun)?.paired
						else { return nil }
						scratch = sample
						var trial = incumbent
						trial.paired = pair
						guard try matches(trial, stock, banks, rows: rows),
							try Qwen4ExpKernelChoice.preferAlternative(
								vector ? "vector gate/up pairs vs incumbent \(rows)"
									: "four gate/up coefficient pairs vs incumbent \(rows)", outputs: 5,
								timeGraphConstruction: false, trials: 14, cutoff: 0.985,
								run: { alt, i in run(alt ? trial : incumbent, cases[i]) ?? [] })
						else { return nil }
						if let resident { return (pair.projection, resident) }
						let all = blocks.compactMap { bankInputs($0) }
						guard all.count == blocks.count else { return nil }
						guard let table = try Coefficients.pack(all, reusing: sample) else { return nil }
						return (pair.projection, table)
					}
					if let (projection, table) = promoted {
						resident = table
						l.paired = (projection, table)
						report(rows, vector ? "vector affine coefficients selected" : "interleaved affine coefficients selected")
					}
				} catch {
					report(rows, "coefficient pack unavailable: \(String(describing: error).prefix(200))")
				}
			}
		}
		if wins, (opening || rows == 104 || rows == 128), let pair = l.paired,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_FOUR_ROWS")
		{
			let incumbent = l
			let result = try? withError { fault -> (Launch, RowTiles)? in
				guard let sample = try rowTiles ?? RowTiles.pack(banks),
					banks.allSatisfy({ sample.lookup($0[9]) != nil }),
					let alt = launches(rows: rows, shared: shared, packetBand: incumbent.packetBand,
						coefficients: pair.bank, vectorPairs: true, tiledRows: true)?.paired
				else { return nil }
				var candidate = incumbent
				candidate.packedRows = (alt.projection, sample)
				guard try matches(candidate, stock, banks, rows: rows),
					try Qwen4ExpKernelChoice.preferAlternative(
						"packed gate/up rows \(rows)", outputs: 5, timeGraphConstruction: false,
						trials: 26, cutoff: 0.995,
						run: { use, j in run(use ? candidate : incumbent, cases[j]) ?? [] })
				else { return nil }
				try fault.check()
				if let rowTiles { return (alt.projection, rowTiles) }
				let all = blocks.compactMap { bankInputs($0) }
				guard all.count == blocks.count,
					let packed = try RowTiles.pack(all, reusing: sample)
				else { return nil }
				try fault.check()
				return (alt.projection, packed)
			}
			if let (projection, packed) = result {
				rowTiles = packed
				l.packedRows = (projection, packed)
				report(rows, "four packed rows selected")
			}
		}
		// A layout alone can miss its cutoff even when the combination
		// wins. Compare the full projection with whichever path is active.
		if wins, (rows == 24 || rows == 104 || rows == 128), let pair = l.paired, rowTilesFraction,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_FOUR_ROWS"),
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_FRACTION"),
			let alt = launches(rows: rows, shared: shared, packetBand: l.packetBand,
				coefficients: pair.bank, vectorPairs: true, tiledRows: true, fraction: true)?.paired
		{
			let prior = l
			let check = rangeKernel.prepare(
				template: [("W", rows)], grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
				outputShapes: [[1]], outputDTypes: [.uint8])
			let result = try? withError { fault -> RowTiles? in
				guard let sample = try rowTiles ?? RowTiles.pack(banks), sample.canShift,
					banks.allSatisfy({ sample.lookup($0[9]) != nil })
				else { return nil }
				var candidate = prior
				candidate.packedRows = (alt.projection, sample)
				candidate.rangeCheck = check
				guard try matches(candidate, stock, banks, rows: rows),
					try Qwen4ExpKernelChoice.preferAlternative(
						"routed gate/up fractional codes \(rows)", outputs: 5,
						timeGraphConstruction: false, trials: 28, cutoff: 0.993,
						run: { use, j in run(use ? candidate : prior, cases[j]) ?? [] })
				else { return nil }
				try fault.check()
				if let rowTiles { return rowTiles }
				let all = blocks.compactMap { bankInputs($0) }
				guard all.count == blocks.count,
					let packed = try RowTiles.pack(all, reusing: sample), packed.canShift
				else { return nil }
				try fault.check()
				return packed
			}
			if let result {
				rowTiles = result
				l.packedRows = (alt.projection, result)
				l.rangeCheck = check
				report(rows, "fractional gate/up codes selected")
			}
		}
		// Geometry E for whichever vector form was selected: SG32 / JG128 / band 128 / run 1
		// instead of SG16 / JG288 / band 32. Only the threadgroup -> (job, tile) map changes: each
		// (packet, tile) is still visited once by one SIMD group with the same per-output order,
		// on the same coefficient table or RowTiles. `DARKBLOOM_QWEN4_GF_VECTOR_E`: `0` off,
		// `force` after the bit check, `race` a plain challenger, unset held (the incumbent must
		// be faster to stay; a failed timing sample keeps the incumbent).
		let vectorE = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_VECTOR_E"]?
			.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
		if wins, rows >= 96, !["0", "off", "false", "no"].contains(vectorE), let pair = l.paired,
			Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_VECTOR_PAIRS")
		{
			let incumbent = l
			let rowsForm = incumbent.packedRows != nil
			let fractionForm = rowsForm && incumbent.rangeCheck != nil
			var trial = incumbent
			// Same (packet, tile) visits and per-output order; only the job band schedule moves.
			let shape = rowsForm && rows == 104 && rowTilesW104Schedule
				? (sg: 32, jobs: 192, band: 64) : (sg: 32, jobs: 128, band: 128)
			if let e = launches(
				rows: rows, shared: shared, packetBand: incumbent.packetBand, coefficients: pair.bank,
				vectorPairs: true, tiledRows: rowsForm, fraction: fractionForm,
				vectorShape: shape)?.paired
			{
				if let packed = incumbent.packedRows { trial.packedRows = (e.projection, packed.bank) }
				else { trial.paired = e }
				let held = vectorE != "race" && vectorE != "force"
				let form = fractionForm ? "fractional codes" : (rowsForm ? "four packed rows" : "vector pairs")
				let take = (try? withError { _ -> Bool in
					guard try matches(trial, stock, banks, rows: rows) else { return false }
					if vectorE == "force" { return true }
					var failed = false
					let challengerWins = try Qwen4ExpKernelChoice.preferAlternative(
						held ? "held: vector E \(form) vs incumbent \(rows)"
							: "vector E \(form) vs incumbent \(rows)", outputs: 5,
						timeGraphConstruction: false, trials: 14, cutoff: 0.985,
						run: { alt, i in
							let y = run((held ? !alt : alt) ? trial : incumbent, cases[i]) ?? []
							if y.count != 5 { failed = true }
							return y
						})
					if failed { return false }
					return held ? !challengerWins : challengerWins
				}) ?? false
				if take { l = trial }
				report(rows, "vector E \(form) \(take ? "selected" : "kept incumbent")\(held ? " (held)" : "")")
				if take, !rowsForm { readByWords(&l, blocks, rows: rows, shared: shared, bank: pair.bank, shape: shape) }
			}
		}
		if wins { accelerate(&l, blocks, rows: rows, banks: banks, tables: &accelTables, stock: stock) }
		if wins { lock.withLock { selected[rows] = l } }
		report(rows, "bit-exact \(wins ? "selected" : "slower")")
	}

	/// `words` of `launches` for the packets' launch: it serves once every layer gives the bits of the launch before it, with all slots in
	/// packets. `DARKBLOOM_QWEN4_GF_WORDS`: the bits of `words` (default 3, at 104 rows 1); 0: none.
	private static let wordsMode = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GF_WORDS"].flatMap { Int($0) } ?? 3
	/// `DARKBLOOM_QWEN4_GF_TURN=0`: without bit 2 at 128 rows.
	private static let turned = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GF_TURN")
	private static func readByWords(
		_ l: inout Launches, _ blocks: [Qwen35SparseMoeBlock], rows: Int, shared: Launch, bank: Coefficients, shape: (sg: Int, jobs: Int, band: Int)
	) {
		let words = rows == 128 ? (wordsMode & 3 == 3 && turned ? 7 : wordsMode & 3) : (rows == 104 ? wordsMode & 1 : 0), all = blocks.compactMap { bankInputs($0) }
		guard words != 0, all.count == blocks.count, l.accel == nil,
			let next = launches(
				rows: rows, shared: shared, packetBand: l.packetBand, coefficients: bank, vectorPairs: true, vectorShape: shape, words: words)?.paired
		else { return }
		let now = l
		l.paired = next
		let trial = l
		let same = (try? withError { fault -> Bool in
			for (i, own) in all.enumerated() {
				for (j, route) in [Route.uneven, .mixed, .random, .same].enumerated() {
					let a = frontInputs(own, rows: rows, route: route, seed: 0x4746_7000 + 8 * i + j, scale: j == 3 ? 4 : 0.25)
					guard let old = run(now, a), let new = run(trial, a), try Qwen4ExpExpertFront.matches(old, new) else { return false }
				}
				try fault.check()
			}
			return true
		}) ?? false
		if !same { l = now }
		report(rows, "packets, words \(words): " + (same ? "bit-exact on \(all.count) layers, serves" : "differs, not used"))
	}

	/// At 128 rows the front's tiles start at 12 slots instead of 14, from `32cabb39` (akki-rock05). `DARKBLOOM_QWEN4_FRONT_CUT_12=0`: no.
	private static let lowCut = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_CUT_12")

	/// The matrix units for the busy experts. Every layer is compared with the front chosen so far, all outputs, bit for
	/// bit; then the two are raced on routes as uneven as a real window's. Anything else leaves the present front.
	private static func accelerate(
		_ l: inout Launches, _ blocks: [Qwen35SparseMoeBlock], rows: Int, banks: [[MLXArray]],
		tables: inout Qwen4ExpAccelFront.Tables?, stock: ([MLXArray]) -> [MLXArray]
	) {
		guard Qwen4ExpAccelFront.enabled, Qwen4ExpAccelFront.widths.contains(rows) else { return }
		let all = blocks.compactMap { bankInputs($0) }, prior = l
		guard all.count == blocks.count else { return report(rows, "matrix units: banks unavailable") }
		var note = "error"
		let made = try? withError { fault -> Launches? in
			if tables == nil { tables = try Qwen4ExpAccelFront.Tables.make(all) }
			try fault.check()
			// Use the lower break-even point only for the full window with
			// independent routing. Retain the common cut for shared routes.
			let initial = Qwen4ExpAccelFront.frontCut
			let canLower = lowCut && rows == 128 && initial.least == 14 && initial.split == 16
				&& initial != Qwen4ExpAccelFront.tailCut(rows: rows)
				&& Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_FRONT_TILE_LEAST"] == nil
			let cut = canLower ? Qwen4ExpAccelFront.Cut(least: 12, split: 16) : initial
			guard let tables, let plan = Qwen4ExpAccelFront.makePlan(rows: rows, tables: tables, cut: cut) else {
				note = "no table"; return nil
			}
			var candidate = prior
			candidate.accel = plan
			guard try matches(candidate, stock, banks, rows: rows) else { note = "differs"; return nil }
			// A few large columns, as real activations have.
			let tall: MLXArray = which(
				MLXRandom.uniform(0.0 ..< 1.0, [1, 1, 2048], key: MLXRandom.key(0x4746_6000)) .< Float(0.004), Float(64), Float(1))
			let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 1), (.same, 4), (.mixed, 0.05)]
			for (i, bank) in all.enumerated() {
				for (j, (route, scale)) in kinds.enumerated() {
					var a = frontInputs(bank, rows: rows, route: route, seed: 0x4746_6100 + 8 * i + j, scale: scale)
					if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
					guard let want = run(prior, a), let got = run(candidate, a), try Qwen4ExpExpertFront.matches(want, got)
					else { note = "layer \(i) input \(j) differs"; return nil }
				}
				try fault.check()
			}
			let cases = (0 ..< 8).map { i in
				frontInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4746_6800 + i, scale: 0.25)
			}
			// One after another, as in a round: a run takes a zero from the output of the run before it.
			let zero = MLXArray(Float(0)).asType(.bfloat16)
			var last: MLXArray?, calls = 0
			let won = try Qwen4ExpKernelChoice.preferAlternative(
				"routed experts on the matrix units \(rows)", outputs: 5, timeGraphConstruction: false, trials: 16, cutoff: 0.985
			) { alt, i in
				var a = cases[(calls / 6 * 3 + i) % cases.count]
				calls += 1
				if i > 0, let last {
					a[0] = a[0] + last
					a[13] = a[13] + last
				}
				guard let out = run(alt ? candidate : prior, a) else { return [] }
				last = out[2][0, 0] * zero
				return out
			}
			try fault.check()
			guard won else {
				note = "cut \(cut.least)/\(cut.split), bit-exact on \(all.count) layers, slower"
				return nil
			}
			var best = candidate
			var bestCut = cut
			if Qwen4ExpAccelFront.leastRaceEnabled {
				for altLeast in [10, 8] where altLeast != cut.least {
					let altCut = Qwen4ExpAccelFront.Cut(least: altLeast, split: cut.split)
					guard let altPlan = Qwen4ExpAccelFront.makePlan(rows: rows, tables: tables, cut: altCut) else { continue }
					var trial = prior
					trial.accel = altPlan
					guard (try? matches(trial, stock, banks, rows: rows)) == true else { continue }
					var altOK = true
					for (i, bank) in all.enumerated() where altOK {
						for (j, (route, scale)) in kinds.enumerated() where altOK {
							var a = frontInputs(bank, rows: rows, route: route, seed: 0x4746_6100 + 8 * i + j, scale: scale)
							if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
							guard let want = run(prior, a), let got = run(trial, a),
								(try? Qwen4ExpExpertFront.matches(want, got)) == true
							else { altOK = false; break }
						}
					}
					guard altOK else { continue }
					let incumbent = best
					var last2: MLXArray?, calls2 = 0
					let altWon = (try? Qwen4ExpKernelChoice.preferAlternative(
						"routed experts cut \(altCut.least)/\(altCut.split) vs \(bestCut.least)/\(bestCut.split) \(rows)", outputs: 5,
						timeGraphConstruction: false, trials: 16, cutoff: 0.99
					) { alt, i in
						var a = cases[(calls2 / 6 * 3 + i) % cases.count]
						calls2 += 1
						if i > 0, let last2 {
							a[0] = a[0] + last2
							a[13] = a[13] + last2
						}
						guard let out = run(alt ? trial : incumbent, a) else { return [] }
						last2 = out[2][0, 0] * zero
						return out
					}) ?? false
					try fault.check()
					if altWon {
						best = trial
						bestCut = altCut
					}
				}
			}
			var tags = ["cut \(bestCut.least)/\(bestCut.split)"]
			// Race unified tile32+tile16 at NT=64, then 32, + 4-SG finishKernel against separate tile32/tile16 NT=32
			for nt in [64, 32] {
				guard let uniPlan = Qwen4ExpAccelFront.makePlan(rows: rows, tables: tables, cut: bestCut, unified64: true, columns: nt)
				else { continue }
				var trial = best
				trial.accel = uniPlan
				var uniOK = (try? matches(trial, stock, banks, rows: rows)) == true
				for (i, bank) in all.enumerated() where uniOK {
					for (j, (route, scale)) in kinds.enumerated() where uniOK {
						var a = frontInputs(bank, rows: rows, route: route, seed: 0x4746_6500 + 8 * i + j, scale: scale)
						if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
						guard let want = run(prior, a), let got = run(trial, a),
							(try? Qwen4ExpExpertFront.matches(want, got)) == true
						else { uniOK = false; break }
					}
				}
				if uniOK {
					let incumbent = best
					var lastU: MLXArray?, callsU = 0
					let uniWon = (try? Qwen4ExpKernelChoice.preferAlternative(
						"routed front unified nt\(nt) \(rows)", outputs: 5,
						timeGraphConstruction: false, trials: 16, cutoff: nt == 64 ? 1.0 : 0.99  // 64: the faster form in 16 races of 16, by 0.1 to 2.2 %
					) { alt, i in
						var a = cases[(callsU / 6 * 3 + i) % cases.count]
						callsU += 1
						if i > 0, let lastU {
							a[0] = a[0] + lastU
							a[13] = a[13] + lastU
						}
						guard let out = run(alt ? trial : incumbent, a) else { return [] }
						lastU = out[2][0, 0] * zero
						return out
					}) ?? false
					try fault.check()
					if uniWon {
						best = trial
						tags = [tags[0], "unified_nt\(nt)"]
					}
				}
			}
			note = "\(tags.joined(separator: "+")), bit-exact on \(all.count) layers, selected"
			return best
		}
		if let made { l = made }
		report(rows, "matrix units: \(note)")
	}

	/// The shared expert's gate and up on the matrix units, after the rest of the front is chosen: alone against the present pair on every
	/// layer, then whole fronts against the one chosen so far, then a race of those two, one run behind the other as in a round.
	static func settleShared(_ blocks: [Qwen35SparseMoeBlock], rows: Int, tables: inout Qwen4ExpSettledGateUp.Table?) {
		guard Qwen4ExpSettledGateUp.enabled, Qwen4ExpSettledGateUp.widths.contains(rows), sharedPlace(rows: rows) == .first, !sharedLate,
			let prior = served(rows: rows), let matrix = prior.matrix, prior.accel != nil else { return }
		guard Qwen4ExpSettledGateUp.nearest else { return Qwen4ExpSettledGateUp.say("the matrix units do not round to nearest") }
		let all = blocks.compactMap { bankInputs($0) }
		let layers = blocks.compactMap { b -> [MLXArray]? in
			guard let gate = Qwen4ExpSettledGateUp.checked(b.sharedExpert.gateProj, k: 2048, n: 512),
				let up = Qwen4ExpSettledGateUp.checked(b.sharedExpert.upProj, k: 2048, n: 512) else { return nil }
			return gate + up
		}
		guard all.count == blocks.count, layers.count == blocks.count else { return Qwen4ExpSettledGateUp.say("a layer has another shape or range") }
		var note = "a launch failed"
		let made = try? withError { fault -> Launches? in
			if tables == nil { tables = try Qwen4ExpSettledGateUp.pack(layers) }
			guard let table = tables else { note = "no room"; return nil }
			try fault.check()
			guard let plan = try Qwen4ExpSettledGateUp.plan(
				w: rows, fronts: all.map { Array($0[0 ..< 9]) }, tables: table, present: { a in matrix.apply(matrix.prep([a[0]]), a[0], a) })
			else { note = "a layer differs"; return nil }
			try fault.check()
			var candidate = prior
			candidate.matrix?.settled = plan
			let cases = (0 ..< 8).map { i in
				frontInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4746_7800 + i, scale: 0.25)
			}
			for a in cases {
				guard let want = run(prior, a), let got = run(candidate, a), try Qwen4ExpExpertFront.matches(want, got)
				else { note = "a whole front differs"; return nil }
			}
			let zero = MLXArray(Float(0)).asType(.bfloat16)
			var last: MLXArray?, calls = 0
			let won = try Qwen4ExpSettledGateUp.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
				"settled shared gate and up \(rows)", outputs: 5, timeGraphConstruction: false, trials: 24, cutoff: 0.993
			) { alt, i in
				var a = cases[(calls / 6 * 3 + i) % cases.count]
				calls += 1
				if i > 0, let last {
					a[0] = a[0] + last
					a[13] = a[13] + last
				}
				guard let out = run(alt ? candidate : prior, a) else { return [] }
				last = out[2][0, 0] * zero
				return out
			}
			try fault.check()
			note = "bit-exact on \(all.count) layers, \(won ? "selected" : "slower")"
			return won ? candidate : nil
		}
		if let made = made ?? nil { lock.withLock { selected[rows] = made } }
		Qwen4ExpSettledGateUp.say("W=\(rows): \(note)")
	}

	/// Load only, for `stepIsFused`. Experts with 1, 2, 3 and 4 rows (8 to 11) beside those with all: packets of every size.
	static func probeIDs(_ rows: Int) -> [UInt32] {
		(0 ..< rows).flatMap { (t: Int) -> [UInt32] in [t == 0 ? 8 : t < 3 ? 9 : t < 6 ? 10 : t < 10 ? 11 : 0, 1, 2, 3, 4, 5, 6, 7] }
	}
	/// In every 16 columns four values of 1, four of 2^-20, then `rest`: 2^-60, or 2^-100 for the packets' other way to read the codes.
	static func probeRow(_ k: Int, rest: Float) -> MLXArray {
		MLXArray((0 ..< k).map { (i: Int) -> Float in i % 16 < 4 ? 1 : i % 16 < 8 ? 0x1p-20 : rest })
	}
	static func filled(_ shape: [Int], _ value: Float) -> MLXArray { contiguous(broadcast(MLXArray(value).asType(.bfloat16), to: shape)) }

	/// Load only. How the packets form a lane's s q + b x. All codes are 1, s = -b = 129 / 128: s q is 2^-25 more than its rounded value, so the lane is
	/// 2^-25 as fma(s, q, b x), 0 if both products round, -2^-25 as fma(b, x, s q). Every lane alike, so the gate shows the sign, times an up of 512.
	/// True: only the first form was found, in packets of 1, 2, 3 and 4 rows and for both ways to read the codes.
	private static func stepIsFused(_ serving: Launches, _ bank: [MLXArray], rows: Int) -> Bool {
		var l = serving
		l.accel = nil
		let half = [12, 512, 32], s = concatenated([filled(half, 129 / 128), filled(half, 1)], axis: 1), b = concatenated([filled(half, -129 / 128), filled(half, 0)], axis: 1)
		if l.paired != nil {
			l.boundCoefficients = stacked([s, b], axis: -1).reshaped([12, 2, 256, 2, 4, 8, 2]).transposed(0, 2, 4, 5, 1, 3, 6).contiguous()
		}
		let words = contiguous(broadcast(MLXArray(UInt32(0x1111_1111)), to: [12, 1024, 256]))
		if l.packedRows != nil { l.boundRows = words }
		var logits = [Float](repeating: 0, count: rows * 256)
		for (i, e) in probeIDs(rows).enumerated() { logits[i / 8 * 256 + Int(e)] = 2 }
		let least = (try? withError { fault -> Float? in
			var all = [MLXArray]()
			for rest: Float in [0x1p-60, 0x1p-100] {
				let x = contiguous(broadcast(probeRow(2048, rest: rest), to: [1, rows, 2048])).asType(.bfloat16)
				let routed: [MLXArray] = [words, s, b, MLXArray(logits, [rows, 256]).asType(.bfloat16)]
				guard let out = run(l, [x] + Array(bank[0 ..< 9]) + routed), out.count == 5 else { return nil }
				all.append(out[2].asType(.float32).min())
			}
			try checkedEval(all)
			try fault.check()
			return all.map { $0.item(Float.self) }.min()
		}) ?? nil
		report(rows, "the packets' step: least probe \(least.map { "\($0)" } ?? "failed")\((least ?? 0) > 0 ? ", fused" : "")")
		return (least ?? 0) > 0
	}

	/// The routed experts' tiles close their own open values, after the rest of the front is chosen: it serves once every layer gives the bits of
	/// the front before it, the four kinds of input `accelerate` compares.
	static func closeOnTiles(_ blocks: [Qwen35SparseMoeBlock], rows: Int, atMost: Int = 2) {
		let all = blocks.compactMap { bankInputs($0) }
		guard let prior = served(rows: rows), let plan = prior.accel, let first = all.first else { return }
		var count = min(atMost, Qwen4ExpAccelFront.count)
		if count == 2, !stepIsFused(prior, first, rows: rows) { count = 1 }
		guard let closing = Qwen4ExpAccelFront.closing(plan, count: count) else { return }
		guard all.count == blocks.count else { return report(rows, "tiles that close: banks unavailable") }
		var next = prior
		next.accel = closing
		let trial = next
		let tall: MLXArray = which(
			MLXRandom.uniform(0.0 ..< 1.0, [1, 1, 2048], key: MLXRandom.key(0x4746_8000)) .< Float(0.004), Float(64), Float(1))
		let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 1), (.same, 4), (.mixed, 0.05), (.uneven, 1)]
		// Activations made to round; every second token has a part near an end of the range, which hides its others.
		let hard = Qwen4ExpAccelTail.Counted.hardRows(rows * 4).reshaped([1, rows, 2048])
		var note = "a launch failed"
		let same = (try? withError { fault -> Bool in
			for (i, own) in all.enumerated() {
				for (j, (route, scale)) in kinds.enumerated() {
					var a = frontInputs(own, rows: rows, route: route, seed: 0x4746_8100 + 8 * i + j, scale: scale)
					if j == 1 { a[0] = contiguous((a[0].asType(.float32) * tall).asType(.bfloat16)) }
					if j == 4 { a[0] = hard }
					guard let want = run(prior, a), let got = run(trial, a) else { return false }
					guard try Qwen4ExpExpertFront.matches(want, got) else { note = "layer \(i) input \(j) differs"; return false }
				}
				try fault.check()
			}
			return true
		}) ?? false
		if same { lock.withLock { selected[rows] = trial } }
		report(rows, "tiles that close\(["", ", counted", ", counted, fused step"][count]): " + (same ? "bit-exact on \(all.count) layers, serves" : "\(note), not used"))
		if !same, count > 0 { closeOnTiles(blocks, rows: rows, atMost: count - 1) }
	}

	/// The launch behind the closing tiles takes in the routed tail's rows pass. It serves once every layer gives the front's values as before, and
	/// for the tail what its own pass makes of them, bit for bit.
	static func joinTailRows(_ blocks: [Qwen35SparseMoeBlock], rows: Int) {
		guard let prior = served(rows: rows), prior.accel?.closing != nil, let tail = Qwen4ExpWideGroupTail.served(rows: rows)?.accel else { return }
		if tail.tables.brief { return report(rows, "the tail's rows with the front's last launch: not joined, they need the norms by expert; the tail's own pass serves") }
		guard let launch = Qwen4ExpAccelTail.joinedRows(rows: rows, count: tail.count) else { return }
		let all = blocks.compactMap { bankInputs($0) }
		guard all.count == blocks.count else { return report(rows, "the tail's rows with the front: banks unavailable") }
		var next = prior
		next.accel?.closing?.joined = launch
		let trial = next
		let kinds: [(Route, Float)] = [(.uneven, 0.25), (.uneven, 1), (.same, 4), (.mixed, 0.05)]
		var note = "a launch failed"
		let same = (try? withError { fault -> Bool in
			for (i, own) in all.enumerated() {
				var equal = [MLXArray]()
				for (j, (route, scale)) in kinds.enumerated() {
					let a = frontInputs(own, rows: rows, route: route, seed: 0x4746_9100 + 8 * i + j, scale: scale)
					guard let want = runWithPackets(prior, a), let got = runWithPackets(trial, a), let cut = got.routed, cut.prepared.count == 3
					else { return false }
					guard try Qwen4ExpExpertFront.matches(want.outputs, got.outputs) else { note = "layer \(i) input \(j) differs"; return false }
					// The places of two launches differ, so the tail's own pass is compared on these.
					let old = tail.prep([got.outputs[2], cut.place]), new = cut.prepared
					guard old.count == 3 else { return false }
					let on: MLXArray = cut.place .>= MLXArray(UInt32(1) << 31), at: MLXArray = which(on, bitwiseAnd(cut.place, MLXArray(UInt32(0xffff))), MLXArray(UInt32(0)))
					for (p, q) in [(old[0].view(dtype: .uint16), new[0].view(dtype: .uint16)), (old[1].view(dtype: .uint32).reshaped([8 * rows + 32, 32]), new[1].view(dtype: .uint32).reshaped([8 * rows + 32, 32]))] {
						let alike: MLXArray = (take(p, at, axis: 0) .== take(q, at, axis: 0)).all(axis: 1)
						equal.append((alike .|| .!on).all())
					}
					equal.append((old[2] .== new[2]).all())
					equal.append(on.any() .|| MLXArray(j == 3))
				}
				try checkedEval(equal)
				try fault.check()
				if let k = equal.firstIndex(where: { !$0.item(Bool.self) }) { note = "layer \(i): test \(k) of the tail's rows"; return false }
			}
			return true
		}) ?? false
		if same { lock.withLock { selected[rows] = trial } }
		report(rows, "the tail's rows with the front's last launch: " + (same ? "bit-exact on \(all.count) layers, serves" : "\(note), not used"))
	}
	static func dropJoinedRows(rows: Int) -> Bool {
		lock.withLock {
			guard selected[rows]?.accel?.closing?.joined != nil else { return false }
			selected[rows]?.accel?.closing?.joined = nil
			return true
		}
	}

	/// `Qwen4ExpSettledGateUp.Closing` on top of front and tail as they serve now. Checked on every layer; true if it is set. The caller then compares blocks.
	static func closeByRows(_ blocks: [Qwen35SparseMoeBlock], rows: Int) -> Bool {
		guard Qwen4ExpSettledGateUp.closeRows, let l = served(rows: rows), l.replay != nil, replaySharedLast, let plan = l.matrix?.settled,
			let tail = Qwen4ExpWideGroupTail.served(rows: rows), tail.closes, let down = tail.matrix?.settled?.product else { return false }
		let all = blocks.compactMap { bankInputs($0) }
		let made = all.count == blocks.count ? try? withError { fault -> Qwen4ExpSettledGateUp.Closing? in
			let made = try Qwen4ExpSettledGateUp.closing(plan, fronts: all.map { Array($0[0 ..< 9]) }, down: down)
			try fault.check()
			return made
		} : nil
		guard let closing = made ?? nil else { Qwen4ExpSettledGateUp.say("W=\(rows): closed by rows: not used"); return false }
		lock.withLock { selected[rows]?.closing = closing }
		return true
	}
	static func setClosing(_ closing: Qwen4ExpSettledGateUp.Closing?, rows: Int) { lock.withLock { selected[rows]?.closing = closing } }

	/// Back to the present pair. True if that changed anything.
	static func dropSettledShared(rows: Int) -> Bool {
		lock.withLock {
			guard selected[rows]?.matrix?.settled != nil else { return false }
			selected[rows]?.matrix?.settled = nil
			selected[rows]?.closing = nil
			Qwen4ExpSettledGateUp.say("W=\(rows): dropped, a whole block differs")
			return true
		}
	}

	/// `Qwen4ExpReplayFront` on top of the front as it serves now, which stays beside it for the tail's cut and to go back to. Checked: what the proof takes
	/// from the machine (`machineFault`); every layer's panel against its weights; on every layer two whole fronts, all outputs, bit for bit, into memory
	/// filled beforehand: `tellingInputs` against the present front, the packets alone and the stock front, and one of 36 pairs of route and size against
	/// the present and the stock front. Then the race, one run behind the other as in a round. True if it serves. `stock`: the layer's number, x and the
	/// router's logits.
	static func serveReplay(
		_ blocks: [Qwen35SparseMoeBlock], rows: Int, panels: [Qwen4ExpPrefillMoEAhead.Panel?], small asked: Bool? = nil,
		stock: (_ layer: Int, _ x: MLXArray, _ logits: MLXArray) -> [MLXArray]?
	) -> Bool {
		let small = asked ?? Qwen4ExpReplayFront.smallWidths.contains(rows)
		guard Qwen4ExpReplayFront.enabled, Qwen4ExpReplayFront.widths.contains(rows), let prior = served(rows: rows) else { return false }
		let start = Date(), all = blocks.compactMap { bankInputs($0) }
		guard let tables = prior.accel?.tables, prior.matrix != nil, !sharedLate, !all.isEmpty, all.count == blocks.count else {
			report(rows, "replay front: off, the present front has no tiles or no shared product")
			return false
		}
		guard panels.count == all.count, panels.allSatisfy({ $0 != nil }) else {
			report(rows, "replay front: off, no prompt panels")
			return false
		}
		var packets = prior
		packets.accel = nil
		packets.tailRoute = nil
		var note = "a launch failed"
		let made = try? withError { fault -> Launches? in
			let known = Qwen4ExpReplayFront.widths.compactMap { served(rows: $0)?.replay }.first { $0.small }?.banks
			guard let banks = try Qwen4ExpReplayFront.Banks.make(all, panels: panels, tables: tables, small: small, known: known),
				let plan = Qwen4ExpReplayFront.makePlan(rows: rows, banks: banks, small: small),
				let filled = Qwen4ExpReplayFront.makePlan(rows: rows, banks: banks, filled: true, small: small)
			else { note = "a panel has another layout or differs\(small ? ", or no room for the 20-bit pairs" : "")"; return nil }
			try fault.check()
			func input(_ x: [UInt16]) -> MLXArray { MLXArray(x, [1, rows, 2048]).view(dtype: .bfloat16) }
			func logits(_ ids: [UInt32]) -> MLXArray {
				var values = [Float](repeating: 0, count: rows * 256)
				for (i, e) in ids.enumerated() { values[i / 8 * 256 + Int(e)] = 2 + 0.1 * Float(i % 8) }
				return MLXArray(values, [rows, 256]).asType(.bfloat16)
			}
			var candidate = prior
			candidate.replay = plan
			candidate.closing = nil
			candidate.replay?.without = Set(Qwen4ExpReplayFront.skips.filter(blocks.indices.contains).map { ObjectIdentifier(blocks[$0]) })
			/// The replay's own launches. nil when they do not run: no present front in their place, as in a round.
			func replayed(_ a: [MLXArray], bank: Qwen4ExpReplayFront.Bank? = nil) -> [MLXArray]? {
				var open: Qwen4ExpSettledGateUp.Open?  // stays nil: `closing` is chosen after the replay
				return (bank ?? filled.bank(a[10], a[11], a[12])).flatMap { runReplay(candidate, filled, $0, a, open: &open)?.outputs }
			}
			let built = Qwen4ExpReplayFront.Built(), beside = Array(all[0][0 ..< 9]) + built.bank
			var plainly = packets
			plainly.paired = nil
			plainly.packedRows = nil
			plainly.rangeCheck = nil
			if let wrong = try Qwen4ExpReplayFront.machineFault(
				rows: rows, plan: filled, built: built, packets: { run(plainly, [$0] + beside + [logits($1)]) },
				whole: { replayed([$0] + beside + [logits($1)], bank: built.replay) })
			{ note = wrong; return nil }
			try fault.check()
			let tall: MLXArray = which(
				MLXRandom.uniform(0.0 ..< 1.0, [1, 1, 2048], key: MLXRandom.key(0x4746_6000)) .< Float(0.004), Float(64), Float(1))
			let routes: [Route] = [.uneven, .mixed, .same, .copy, .random, .singles], scales: [Float] = [0.25, 1, 4, 0.05, 1e-36, 0]  // 0: large columns
			var kept = 0
			for (i, bank) in all.enumerated() {
				let scale = scales[(i + i / 6) % 6]
				var b = frontInputs(bank, rows: rows, route: routes[i % 6], seed: 0x4746_7400 + i, scale: scale == 0 ? 1 : scale)
				if scale == 0 { b[0] = contiguous((b[0].asType(.float32) * tall).asType(.bfloat16)) }
				let telling = Qwen4ExpReplayFront.tellingInputs(rows: rows, layer: i), a = [input(telling.x)] + bank + [logits(telling.ids)]
				guard let now = run(prior, a), let order = run(packets, a), let usual = stock(i, a[0], a[13]), let got = replayed(a),
					let nowB = run(prior, b), let usualB = stock(i, b[0], b[13]), let gotB = replayed(b),
					try Qwen4ExpExpertFront.matches(now + order + usual + nowB + usualB, got + got + got + gotB + gotB)
				else { note = "layer \(i) differs"; return nil }
				try fault.check()
				// Every expert that keeps the full pairs, in turn at each rank, beside seven others.
				guard small, let full = filled.bank(bank[9], bank[10], bank[11])?.small?.full, !full.isEmpty else { continue }
				kept += full.count
				let ids = (0 ..< 8 * rows).map { at in UInt32((full[at / 8 % full.count] + 31 * ((at % 8 + at / 8) % 8)) % 256) }
				let c = [input(telling.x)] + bank + [logits(ids)]
				guard let order = run(packets, c), let usual = stock(i, c[0], c[13]), let got = replayed(c), try Qwen4ExpExpertFront.matches(order + usual, got + got)
				else { note = "layer \(i) differs where the full pairs are read"; return nil }
				try fault.check()
			}
			let checked = "serves all layers but \(Qwen4ExpReplayFront.skips.sorted()), bit-exact on \(all.count) layers in \(String(format: "%.1f", Date().timeIntervalSince(start))) s"
			let cases = (0 ..< 8).map { i in
				frontInputs(all[(2 * i + 1) * all.count / 16], rows: rows, route: .uneven, seed: 0x4746_7600 + i, scale: 0.25)
			}
			let zero = MLXArray(Float(0)).asType(.bfloat16)
			var last: MLXArray?, calls = 0
			// With the routed tail's rows pass on both sides: the present front's last launch can have it in it, the replay leaves it to the tail.
			let tail = Qwen4ExpWideGroupTail.served(rows: rows)?.accel
			func timed(_ l: Launches, _ a: [MLXArray]) -> [MLXArray] {
				guard let out = runWithPackets(l, a), let tail else { return run(l, a) ?? [] }
				guard let cut = out.routed else { return [] }
				return out.outputs + (cut.prepared.isEmpty ? tail.rowsAlone(out.outputs[2], cut.place) : cut.prepared)
			}
			let won = try Qwen4ExpKernelChoice.preferAlternative(
				"routed front replay \(rows)", outputs: tail == nil ? 5 : 8, timeGraphConstruction: false, trials: 24, cutoff: 0.985
			) { alt, i in
				var a = cases[(calls / 6 * 3 + i) % cases.count]
				calls += 1
				if i > 0, let last {
					a[0] = a[0] + last
					a[13] = a[13] + last
				}
				let out = timed(alt ? candidate : prior, a)
				guard out.count >= 5 else { return [] }
				last = out[2][0, 0] * zero
				return out
			}
			try fault.check()
			let table = small ? "20-bit pairs (\(all.count * 256 * Qwen4ExpReplayFront.Small.bytesPerExpert >> 20) MB, \(kept) experts keep the full ones)\(banks.held ? " from the prompt's panels" : ""), " : ""
			let marks = small && banks.streamed && Qwen4ExpReplayFront.localMarks ? (Qwen4ExpReplayFront.holdPairs ? "local marks, pairs in registers, " : "local marks, ") : ""
			let order = small && Qwen4ExpReplayFront.scalesFirst ? "scales first, " : ""
			note = "\(table)\(marks)\(order)\(checked), \(won ? "selected" : "slower")"
			return won ? candidate : nil
		}
		if let made { lock.withLock { selected[rows] = made } }
		report(rows, "replay front: \(note)")
		if made == nil, small { return serveReplay(blocks, rows: rows, panels: panels, small: false, stock: stock) }
		return made != nil
	}

	// MARK: The replay's codes in the order of the matrix units (`Qwen4ExpReplayFront.UnitForm`)

	/// Behind both widths' choices: the copy of the codes that the replay front reads gets the order of the matrix units, for 104 and 128 rows or for neither.
	/// Checked: first the machine's part at both widths (`machineFault`: places of the registers, exact sums, every code at every place), which costs a refusal
	/// next to nothing; then every layer's new copy against its bank, and with it whole fronts at both widths against the front as it serves now and the
	/// packets alone, where two planted faults have to be noticed. Then the race (`unitsWin`). Up to there the present copy serves untouched and at most four
	/// layers have both. Then the copies are exchanged a layer at a
	/// time. `reset` drops the traces, which hold copies; `whole` compares whole blocks at a width. True if the new order serves.
	static func serveUnitCodes(_ blocks: [Qwen35SparseMoeBlock], reset: () -> Void, whole: (_ rows: Int) -> Bool) -> Bool {
		typealias Replay = Qwen4ExpReplayFront
		guard Replay.unitCodesEnabled else { return false }
		let start = Date(), all: [[MLXArray]] = blocks.compactMap { bankInputs($0) }
		func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-wide-grouped-front] codes in the units' order: \(text)\n".utf8)) }
		let offered: Bool = Replay.widths.allSatisfy { w in served(rows: w)?.replay.map { $0.small && $0.banks.streamed && !$0.units } == true }
		guard offered, all.count == blocks.count, all.count >= 8 else { say("off, no copy of the codes serves at both widths"); return false }
		if let two = notOneCopy(all) { say("off, \(two)"); return false }
		let cap: Int = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
		guard Memory.activeMemory + (6 << 28) + min(25 << 30, cap / 3) < cap else { say("off, no room for the race"); return false }
		var note = "a launch failed"
		let better: Bool? = try? withError { fault -> Bool in
			if let wrong = try unitsDiffer(all) { note = wrong; return false }
			try fault.check()
			note = String(format: "bit-exact on %d layers in %.1f s, then a launch failed", all.count, Date().timeIntervalSince(start))
			var texts = [String]()
			for w in Replay.widths {
				let race: (won: Bool, text: String) = try unitsWin(all, rows: w)
				try fault.check()
				texts.append(race.text)
				note = texts.joined(separator: "; ")
				guard race.won else { note += ": not faster beyond noise, the order before stays"; return false }
			}
			return true
		}
		Memory.clearCache()
		guard better == true else { say(note); return false }
		say(note)
		let failed: String? = changeOrder(all, reset: reset, whole: whole)
		say(failed.map { "not served, \($0)" } ?? String(format: "serve, bit-exact on %d layers in %.1f s", all.count, Date().timeIntervalSince(start)))
		return failed == nil
	}

	/// nil if the widths' banks are the same arrays on every layer: one exchange changes what both read. Else what differs.
	private static func notOneCopy(_ all: [[MLXArray]]) -> String? {
		typealias Key = Qwen4ExpWideWindow.MatrixBank
		let banks: [Qwen4ExpReplayFront.Banks] = Qwen4ExpReplayFront.widths.compactMap { served(rows: $0)?.replay?.banks }
		guard banks.count == Qwen4ExpReplayFront.widths.count, let first = banks.first else { return "no copy serves" }
		func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
			if a === b { return true }
			guard let one = Key.key(a, a, a), let two = Key.key(b, b, b) else { return false }
			return one == two
		}
		for (i, b) in all.enumerated() {
			guard let own = first.lookup(b[9], b[10], b[11]), let codes = own.stream else { return "layer \(i) has no copy" }
			for other in banks.dropFirst() {
				guard let bank = other.lookup(b[9], b[10], b[11]), let copy = bank.stream, copy.units == codes.units, same(copy.codes, codes.codes) else {
					return "layer \(i): the widths have copies of their own"
				}
				guard same(bank.panel, own.panel), same(bank.coef, own.coef), bank.small?.full == own.small?.full else { return "layer \(i): the widths have other banks" }
				if let one = own.small, let two = bank.small, !same(one.pairs, two.pairs) || !same(one.keys, two.keys) { return "layer \(i): the widths have other pairs" }
			}
		}
		return nil
	}

	/// The copies of all layers into the new order, and whole blocks compared; if anything fails, back again. While it runs no replay front serves. nil: the new
	/// order serves at both widths. Else why not, and the order before serves again; where even that does not come back, the front beside the replay does.
	/// It does not start, and nothing changes, unless `room` bytes of the working set the device recommends are free: a launch that fails for lack of memory
	/// would fail those behind it too.
	static func changeOrder(_ all: [[MLXArray]], room: Int = 2 << 30, reset: () -> Void, whole: (_ rows: Int) -> Bool) -> String? {
		typealias Replay = Qwen4ExpReplayFront
		let widths: [Int] = Replay.widths
		let without: [Set<ObjectIdentifier>] = widths.compactMap { served(rows: $0)?.replay?.without }
		guard without.count == widths.count, var banks = served(rows: widths[0])?.replay?.banks else { return "no copy serves" }
		if let two = notOneCopy(all) { return two }
		Memory.clearCache()
		let advised: Int = GPU.maxRecommendedWorkingSetBytes() ?? 0, free: Int = advised - Memory.activeMemory
		guard free >= room else { return "\(free >> 20) MiB of the working set are free, \(room >> 20) are asked for" }
		func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-wide-grouped-front] codes exchanged: \(text)\n".utf8)) }
		func takeDown() {
			lock.withLock { for w in widths { selected[w]?.replay = nil } }
			reset()
			Memory.clearCache()
		}
		func serve(units: Bool) -> Bool {
			var plans = [Replay.Plan]()
			for (w, blocks) in zip(widths, without) {
				guard var plan = Replay.makePlan(rows: w, banks: banks, small: true, units: units ? .served : nil) else { return false }
				plan.without = blocks
				plans.append(plan)
			}
			lock.withLock { for (w, plan) in zip(widths, plans) { selected[w]?.replay = plan } }
			reset()
			return true
		}
		defer { Memory.clearCache() }
		takeDown()
		let start = Date(), before: Int = Memory.activeMemory
		var moved = 0, most = before
		var failed: String? = move(all, &banks, &moved, &most, units: true)
		if failed == nil {
			let mib: [Int] = [before, most, Memory.activeMemory].map { $0 >> 20 }
			say(String(format: "%d layers in %.2f s, active memory %d MiB before, %d at most, %d after", moved, Date().timeIntervalSince(start), mib[0], mib[1], mib[2]))
			if !serve(units: true) { failed = "a launch is not there" } else if widths.allSatisfy({ whole($0) }) { return nil } else { failed = "a whole block differs" }
			takeDown()
		}
		// Only the layers that have changed go back; a failure there has one more try, from the layer where it stopped.
		var lost: String? = move(all, &banks, &moved, &most, units: false)
		if lost != nil { lost = move(all, &banks, &moved, &most, units: false) }
		if lost == nil, serve(units: false) {
			for w in widths where !whole(w) { dropReplay(rows: w) }
			say("the order before serves again")
		} else {
			say("the order before did not come back, \(lost ?? "a launch is not there"): the front beside the replay serves")
		}
		reset()
		return failed
	}

	/// Layers `moved` ..< all, first to last, into the new order, or the first `moved` back, last to first. Each new copy is compared with its bank before it
	/// takes the place of the old one, which goes then. If somebody else holds the old ones, active memory grows with every layer, and the way there stops at
	/// three of them; the way back does not look at that. nil, or why it stopped, with `moved` right.
	private static func move(
		_ all: [[MLXArray]], _ banks: inout Qwen4ExpReplayFront.Banks, _ moved: inout Int, _ most: inout Int, units: Bool
	) -> String? {
		let before: Int = Memory.activeMemory
		var note = "a launch failed"
		let done: Bool? = try? withError { fault -> Bool in
			while units ? moved < all.count : moved > 0 {
				let i: Int = units ? moved : moved - 1
				let made: Qwen4ExpReplayFront.Stream? = try banks.codes(all[i][9 ..< 12], units: units)
				try fault.check()
				most = max(most, Memory.activeMemory)
				guard let made, banks.exchange(all[i][9 ..< 12], made) else { note = "layer \(i)'s copy differs"; return false }
				moved = units ? i + 1 : i
				guard !units || Memory.activeMemory < before + 3 * made.codes.nbytes else { note = "somebody holds the copies of before"; return false }
			}
			return true
		}
		return done == true ? nil : note
	}

	/// One width's replay front with another tile, beside the front as it serves now and the packets alone. `faults`: the same tile with a planted fault each.
	private struct Beside {
		let rows: Int
		let now, packets: Launches
		let replay: Qwen4ExpReplayFront.Plan
		let plan: Qwen4ExpReplayFront.Plan
		let faults: [Qwen4ExpReplayFront.Plan]

		init?(rows: Int, plan: (Qwen4ExpReplayFront.Banks) -> Qwen4ExpReplayFront.Plan?, faults: [(Qwen4ExpReplayFront.Banks) -> Qwen4ExpReplayFront.Plan?]) {
			guard let now = served(rows: rows), let replay = now.replay, let made = plan(replay.banks) else { return nil }
			let wrong: [Qwen4ExpReplayFront.Plan] = faults.compactMap { $0(replay.banks) }
			guard wrong.count == faults.count else { return nil }
			var packets = now
			packets.replay = nil
			packets.accel = nil
			packets.tailRoute = nil
			(self.rows, self.now, self.packets, self.replay, self.plan, self.faults) = (rows, now, packets, replay, made, wrong)
		}

		func input(_ x: [UInt16]) -> MLXArray { MLXArray(x, [1, rows, 2048]).view(dtype: .bfloat16) }
		func logits(_ ids: [UInt32]) -> MLXArray {
			var values = [Float](repeating: 0, count: rows * 256)
			for (i, e) in ids.enumerated() { values[i / 8 * 256 + Int(e)] = 2 + 0.1 * Float(i % 8) }
			return MLXArray(values, [rows, 256]).asType(.bfloat16)
		}
		func fronts(_ p: Qwen4ExpReplayFront.Plan, _ bank: Qwen4ExpReplayFront.Bank, _ a: [MLXArray]) -> [MLXArray]? {
			var whole = now, open: Qwen4ExpSettledGateUp.Open?
			whole.closing = nil  // as `run`: every output formed
			return runReplay(whole, p, bank, a, open: &open)?.outputs
		}

		/// What depends on no layer. `built`: with its copy in the plan's order.
		func machine(_ first: [MLXArray], _ built: Qwen4ExpReplayFront.Built) throws -> String? {
			var plainly = packets
			plainly.paired = nil
			plainly.packedRows = nil
			plainly.rangeCheck = nil
			let bank: Qwen4ExpReplayFront.Bank = built.replay, beside: [MLXArray] = Array(first[0 ..< 9]) + built.bank
			return try Qwen4ExpReplayFront.machineFault(
				rows: rows, plan: plan, built: built, packets: { run(plainly, [$0] + beside + [logits($1)]) },
				whole: { fronts(plan, bank, [$0] + beside + [logits($1)]) })
		}

		/// Whole fronts of layer `i`, whose bank `other` has the copy in the plan's order.
		func layer(_ i: Int, _ bank: [MLXArray], _ other: Qwen4ExpReplayFront.Bank) throws -> String? {
			let routes: [Route] = [.uneven, .mixed, .same, .copy, .random, .singles], scales: [Float] = [0.25, 1, 4, 0.05, 1e-36]
			let telling = Qwen4ExpReplayFront.tellingInputs(rows: rows, layer: i), x: MLXArray = input(telling.x)
			var cases: [[MLXArray]] = [[x] + bank + [logits(telling.ids)]]
			cases.append(frontInputs(bank, rows: rows, route: routes[i % 6], seed: 0x5543_7400 + i, scale: scales[(i + i / 5) % 5]))
			if let full = other.small?.full, !full.isEmpty {  // the experts that keep the full pairs
				let ids: [UInt32] = (0 ..< 8 * rows).map { at in UInt32((full[at / 8 % full.count] + 31 * ((at % 8 + at / 8) % 8)) % 256) }
				cases.append([x] + bank + [logits(ids)])
			}
			for (k, a) in cases.enumerated() {
				guard let want = run(now, a), let order = run(packets, a), let got = fronts(plan, other, a) else { return "a launch failed" }
				guard try Qwen4ExpExpertFront.matches(want + order, got + got) else { return "layer \(i) differs" }
				guard k == 0 else { continue }
				for fault in faults {
					guard let one = fronts(fault, other, a) else { return "a launch failed" }
					guard try !Qwen4ExpExpertFront.matches([want[2]], [one[2]]) else { return "layer \(i): a planted fault was not noticed" }
				}
			}
			return nil
		}
	}

	/// nil where the machine's part holds at both widths, and then both widths' whole fronts have the present bits on every layer and both planted faults are
	/// noticed; else what is wrong. Both widths read one new copy of a layer.
	private static func unitsDiffer(_ all: [[MLXArray]]) throws -> String? {
		typealias Replay = Qwen4ExpReplayFront
		func form(_ w: Int, _ f: Replay.UnitForm) -> (Replay.Banks) -> Replay.Plan? { { Replay.makePlan(rows: w, banks: $0, filled: true, small: true, units: f) } }
		let sides: [Beside] = Replay.widths.compactMap { w in Beside(rows: w, plan: form(w, .served), faults: [form(w, .swapped), form(w, .plain)]) }
		guard sides.count == Replay.widths.count, let banks = sides.first?.replay.banks else { return "a text is not there" }
		var built = Replay.Built()
		guard let made = Replay.packUnits(built.replay.panel) else { return "the made bank has no copy" }
		built.replay.stream = Replay.Stream(codes: made, units: true)
		for side in sides {
			if let wrong = try side.machine(all[0], built) { return "\(side.rows) rows: \(wrong)" }
		}
		for (i, bank) in all.enumerated() {
			guard var other = banks.lookup(bank[9], bank[10], bank[11]) else { return "layer \(i) has no bank" }
			guard let copy = try banks.codes(bank[9 ..< 12], units: true) else { return "layer \(i)'s copy differs from its bank" }
			other.stream = copy
			for side in sides {
				if let wrong = try side.layer(i, bank, other) { return "\(side.rows) rows: \(wrong)" }
			}
		}
		return nil
	}

	/// The race of the two orders at one width: whole fronts of four layers, each waiting for the one before, on routes as uneven as a recorded round's (about
	/// 126 experts and 156 fragments a layer at 128 rows, 118 and 140 at 104; four sets in turn). Each order reads a copy of its own, some 600 MB a sample, so
	/// neither finds its codes in a cache. 96 pairs, the first side in turn. The new order wins if the mean of the pairs' differences is above two standard
	/// errors and it is faster in two thirds of the pairs.
	private static func unitsWin(_ all: [[MLXArray]], rows: Int) throws -> (won: Bool, text: String) {
		typealias Replay = Qwen4ExpReplayFront
		let lost: (Bool, String) = (false, "\(rows) rows: not timed")
		guard let now = served(rows: rows), let replay = now.replay, let plan = Replay.makePlan(rows: rows, banks: replay.banks, small: true, units: .served) else { return lost }
		let picks: [Int] = (0 ..< 4).map { (2 * $0 + 1) * all.count / 8 }
		var old = [Launches](), new = [Launches]()
		for i in picks {
			let b: [MLXArray] = all[i]
			guard let bank = replay.banks.lookup(b[9], b[10], b[11]), let copy = try replay.banks.codes(b[9 ..< 12], units: true) else { return lost }
			var one = now, two = now
			one.replay?.bound = bank
			two.replay = plan
			two.replay?.without = replay.without
			two.replay?.bound = bank
			two.replay?.bound?.stream = copy
			old.append(one)
			new.append(two)
		}
		return try replayRace(all, rows: rows, picks: picks, old: old, new: new)
	}

	/// Verify every operand and destination coordinate used by a short fragment.
	private static func pairedLayout(units: Bool) -> Bool {
		(try? withError { fault -> Bool in
			let source = """
const uint lane = thread_index_in_simdgroup;
const uint x = 4u * ((lane & 1u) + ((lane >> 2u) & 2u));
const uint y = ((lane >> 1u) & 3u) + ((lane >> 2u) & 4u);
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto a = op.template get_left_input_cooperative_tensor<bfloat, TYPE, float>();
auto w = op.template get_right_input_cooperative_tensor<bfloat, TYPE, float>();
auto v = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(w)>, float>();
valid[lane] = 0u;
if (a.get_capacity() != 16 || w.get_capacity() != 32 || v.get_capacity() != 16) return;
for (ushort j = 0; j < 32; ++j) {
  if (!w.is_valid_element(j)) return;
  const auto t = w.get_multidimensional_index(j);
  if (t[0] != x + (j & 3u) + (j & 16u) || t[1] != y + 2u * (j & 12u)) return;
  if (j >= 16) continue;
  if (!a.is_valid_element(j) || !v.is_valid_element(j)) return;
  const auto b = a.get_multidimensional_index(j), c = v.get_multidimensional_index(j);
  if (b[0] != x + (j & 3u) + 2u * (j & 8u) || b[1] != y + 2u * (j & 4u)) return;
  if (c[0] != b[0] || c[1] != b[1]) return;
}
valid[lane] = marker[lane];
"""
			let kind = units ? "int8_t" : "half"
			let test = MLXFast.metalKernel(name: "qwen4_replay_pair_layout_" + kind, inputNames: ["marker"], outputNames: ["valid"],
				source: source.replacingOccurrences(of: "TYPE", with: kind), header: Qwen4ExpReplayFront.matrixHeader, ensureRowContiguous: true)
			let marks = (1 ... 32).map { UInt32($0) }
			guard let got = test([MLXArray(marks)], grid: (32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[32]], outputDTypes: [.uint32]).first else { return false }
			try checkedEval(got)
			try fault.check()
			return got.asArray(UInt32.self) == marks
		}) ?? false
	}

	/// Compare independent launch choices on exactly the same routed data.
	/// Keep each improvement only after a positive paired result and a full
	/// comparison with the normal MoE path. Reuse the winning plan on the
	/// next comparison, including its sum layout and code order.
	static func tuneReplay(_ blocks: [Qwen35SparseMoeBlock], rows: Int, checkTraces: () -> Bool) {
		typealias S = Qwen4ExpReplayFront.Schedule
		let simd = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_SIMD")
		var options = [(String, S)]()
		// Off by default: about 0.22 ms more at 128 rows on an M5 Max (4e3cdad2). `DARKBLOOM_QWEN4_REPLAY_SHARED_SUMS=1`: offered.
		if Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_SHARED_SUMS"] == "1" {
			options.append(("shared sums", .sharedSums))
		}
		if simd {
			options += [("packed rows", .packedRows), ("scale shuffle", .registerScales),
				("two reads ahead", .lookahead),
				("adjacent fragments", .neighbour)]
			if served(rows: rows)?.replay?.units == true { options.append(("four integer steps", .unrollUnits)) }
			if let plan = served(rows: rows)?.replay, plan.small,
				Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_REPLAY_PAIRED_PRODUCTS"), pairedLayout(units: plan.units)
			{ options.append(("paired short products", .pairedProducts)) }
		}
		var tried = Set<Int>()
		for (label, feature) in options {
			guard let launch = served(rows: rows), let base = launch.replay else { return }
			let next = base.scheduling.union(feature)
			guard next != base.scheduling, tried.insert(next.rawValue).inserted,
				let plan = Qwen4ExpReplayFront.scheduled(base, next)
			else { continue }
			checkReplay(blocks, rows: rows, now: launch, base: base, plan: plan, label: label, checkTraces: checkTraces)
		}
		// Off by default: never timed on an M5, and spariev's form of the same idea was in the set judged slower (b851c1f5). `DARKBLOOM_QWEN4_REPLAY_JOINT_ROUTE=1`: offered.
		if Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_REPLAY_JOINT_ROUTE"] == "1",
			let launch = served(rows: rows), let base = launch.replay, base.joint == nil,
			let combined = Qwen4ExpReplayFront.jointRoute(rows)
		{
			var next = base
			next.joint = combined
			checkReplay(blocks, rows: rows, now: launch, base: base, plan: next, label: "one route", checkTraces: checkTraces)
		}
	}

	private static func checkReplay(
		_ blocks: [Qwen35SparseMoeBlock], rows: Int, now: Launches,
		base: Qwen4ExpReplayFront.Plan, plan: Qwen4ExpReplayFront.Plan,
		label: String, checkTraces: () -> Bool
	) {
		typealias Replay = Qwen4ExpReplayFront
		let all: [[MLXArray]] = blocks.compactMap { bankInputs($0) }
		guard all.count == blocks.count, all.count >= 8 else { return }
		var note: String = "launch failed"
		defer { report(rows, "replay \(label) [\(plan.scheduling.rawValue)]: " + note) }
		var other: Launches = now
		other.replay = plan
		let use: Bool? = try? withError { fault -> Bool in
			let routes: [Route] = [.uneven, .same, .mixed, .singles, .copy, .random]
			for (i, b) in all.enumerated() {
				guard let bank: Replay.Bank = base.bank(b[9], b[10], b[11]) else { return false }
				let probe: (x: [UInt16], ids: [UInt32]) = Replay.tellingInputs(rows: rows, layer: i)
				let x: MLXArray = MLXArray(probe.x, [1, rows, 2048]).view(dtype: .bfloat16)
				let seed: Int = 0x5355_4D00 + i
				let random: MLXArray = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
				let ids: [UInt32] = routeIDs(routes[i % routes.count], rows: rows, seed: seed)
				var cases: [(MLXArray, [UInt32])] = [(x, probe.ids), (random, ids)]
				// Force the rare correction path, both fragment heights and
				// very uneven occupancy, including an all-marked input.
				if i == 1 || i == all.count - 1 {
					let tiny = (random.asType(.float32) * Float(0x1p-70)).asType(.bfloat16)
					cases.append((tiny, routeIDs(.uneven, rows: rows, seed: seed + 193)))
				}
				for (input, choices) in cases {
					let idsArray = MLXArray(choices, [rows, 8])
					let r: [MLXArray] = base.route([idsArray])
					let route = plan.joint?([idsArray]) ?? r
					guard route.count == (plan.joint == nil ? 3 : 13) else { return false }
					let before: [MLXArray] = base.prep([input])
					let after: [MLXArray] = plan.prep([input])
					guard r.count == 3, before.count == 3, after.count == 3,
						let want: MLXArray = base.rowsOut(before, x: input, bank, r[0], r[1], r[2]),
						let got: MLXArray = plan.rowsOut(after, x: input, bank, route[0], route[1], route[2]),
						try Qwen4ExpExpertFront.matches([want, before[2]], [got, after[2]])
					else { note = "layer \(i) failed or differed"; return false }
					try fault.check()
				}
			}
			let picks: [Int] = (0 ..< 4).map { (2 * $0 + 1) * all.count / 8 }
			let old: [Launches] = Array(repeating: now, count: picks.count)
			let new: [Launches] = Array(repeating: other, count: picks.count)
			let race: (won: Bool, text: String) = try replayRace(all, rows: rows, picks: picks, old: old, new: new)
			try fault.check()
			note = "bit-exact on \(all.count) layers, " + race.text
			return race.won
		}
		guard use == true else { note += ", kept original"; return }
		lock.withLock { selected[rows]?.replay = plan }
		if checkTraces() { note += ", serving"; return }
		lock.withLock { selected[rows]?.replay = base }
		_ = checkTraces()
		note += ", block check failed, restored original"
	}

	private static func replayRace(
		_ all: [[MLXArray]], rows: Int, picks: [Int], old: [Launches], new: [Launches]
	) throws -> (won: Bool, text: String) {
		let lost: (Bool, String) = (false, "\(rows) rows: not timed")
		let sets: [[[MLXArray]]] = (0 ..< 4).map { t in
			picks.enumerated().map { k, i in frontInputs(all[i], rows: rows, route: .uneven, seed: 0x5543_7600 + 8 * t + k, scale: 0.25) }
		}
		try checkedEval(sets.flatMap { $0.flatMap { [$0[0], $0[13]] } })
		let zero: MLXArray = MLXArray(Float(0)).asType(.bfloat16)
		func sample(_ side: [Launches], _ set: [[MLXArray]]) throws -> Double? {
			var keep = [MLXArray](), last: MLXArray?
			for (l, case0) in zip(side, set) {
				var a: [MLXArray] = case0
				if let last {
					a[0] = a[0] + last
					a[13] = a[13] + last
				}
				guard let out = run(l, a), out.count >= 5 else { return nil }
				last = out[2][0, 0] * zero
				keep += out
			}
			let start = DispatchTime.now().uptimeNanoseconds
			try checkedEval(keep)
			return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e3 / Double(side.count)
		}
		let pairs = 96
		var gains = [Double](), before = 0.0
		for t in -4 ..< pairs {
			let set: [[MLXArray]] = sets[(t + 4) / 2 % 4], first: Bool = t % 2 == 0
			guard let a = try sample(first ? new : old, set), let b = try sample(first ? old : new, set) else { return lost }
			guard t >= 0 else { continue }
			gains.append(first ? b - a : a - b)
			before += (first ? b : a) / Double(pairs)
		}
		let n = Double(pairs), mean: Double = gains.reduce(0, +) / n
		let squares: Double = gains.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
		let error: Double = (squares / (n - 1) / n).squareRoot()
		let faster: Int = gains.filter { $0 > 0 }.count
		let text: String = String(format: "%d rows: %.2f us a layer less than %.1f, standard error %.2f, %d of %d pairs faster", rows, mean, before, error, faster, pairs)
		return (mean > 2 * error && 3 * faster >= 2 * pairs, text)
	}

	/// Back to the front beside it.
	static func dropReplay(rows: Int) {
		lock.withLock { selected[rows]?.replay = nil }
		report(rows, "replay front: dropped, a whole block differs")
	}

	private static func report(_ rows: Int, _ text: String) {
		FileHandle.standardError.write(Data("[qwen4-wide-grouped-front] \(rows) rows: \(text)\n".utf8))
	}

	/// The stock front's weight inputs `w_g, s_g, b_g, w_u, s_u, b_u, w_l, s_l,
	/// b_l, w_r, s_r, b_r`.
	private static func bankInputs(_ block: Qwen35SparseMoeBlock) -> [MLXArray]? {
		guard let gate = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
			let up = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 4),
			let gateLogit = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: 4),
			let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([4, 8], dtype: .uint32)),
			banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
			banks.gateUp.weight.shape == [256, 1024, 256],
			banks.gateUp.scales.shape == [256, 1024, 32],
			banks.gateUp.biases.shape == [256, 1024, 32]
		else { return nil }
		let routed = banks.gateUp
		return [
			gate.weight, gate.scales, gate.biases,
			up.weight, up.scales, up.biases,
			gateLogit.weight, gateLogit.scales, gateLogit.biases,
			routed.weight, routed.scales, routed.biases,
		]
	}

	enum Route { case copy, random, same, singles, mixed, uneven }

	/// Expert ids per row: `copy` keeps about five of the previous row's eight,
	/// `same` gives every row one set, `singles` gives every slot its own
	/// expert, `mixed` gives expert loads 1...4 and more, `uneven` loads as in real
	/// windows: some 120 experts, the first with two thirds of the rows.
	static func routeIDs(_ route: Route, rows: Int, seed: Int) -> [UInt32] {
		var state = UInt64(truncatingIfNeeded: seed) &* 0x9E37_79B9_7F4A_7C15 | 1
		func next(_ n: Int) -> Int {
			state ^= state << 13; state ^= state >> 7; state ^= state << 17
			return Int(state % UInt64(n))
		}
		func sample(_ pool: [Int], _ k: Int) -> [Int] {
			var p = pool
			for i in 0 ..< k { p.swapAt(i, i + next(p.count - i)) }
			return Array(p[0 ..< k])
		}
		var out = [Int]()
		switch route {
		case .random:
			for _ in 0 ..< rows { out += sample(Array(0 ..< 256), 8) }
		case .same:
			let set = sample(Array(0 ..< 256), 8)
			for _ in 0 ..< rows { out += sample(set, 8) }
		case .singles:
			// Distinct experts in each block of 32 rows.
			for _ in 0 ..< (rows + 31) / 32 { out += sample(Array(0 ..< 256), 256) }
			out = Array(out[0 ..< 8 * rows])
		case .mixed:
			let pool = sample(Array(0 ..< 256), 24)
			for t in 0 ..< rows { out += sample(Array(pool[(t % 3) ..< (t % 3) + 8 + t % 13]), 8) }
		case .uneven:
			let order = sample(Array(0 ..< 256), 256)
			for _ in 0 ..< rows {
				let keys = (0 ..< 256).map { i -> (Double, Int) in
					let u = (Double(next(1 << 30)) + 0.5) / Double(1 << 30)
					return (-0.48 * Double(i).squareRoot() - log(-log(u)), order[i])
				}
				out += keys.sorted { $0.0 > $1.0 }.prefix(8).map(\.1)
			}
		case .copy:
			var cur = sample(Array(0 ..< 256), 8)
			for _ in 0 ..< rows {
				out += cur
				let keep = sample(cur, 5)
				cur = keep + sample((0 ..< 256).filter { !keep.contains($0) }, 3)
			}
		}
		return out.map { UInt32($0) }
	}

	/// Stock-order front inputs over one layer's banks: `[x] + banks + [logits]`.
	private static func frontInputs(
		_ banks: [MLXArray], rows: Int, route: Route, seed: Int, scale: Float = 1
	) -> [MLXArray] {
		let k = MLXRandom.split(key: MLXRandom.key(UInt64(seed)), into: 2)
		let x = (MLXRandom.normal([1, rows, 2048], key: k[0]) * scale).asType(.bfloat16)
		let ids = routeIDs(route, rows: rows, seed: seed)
		var values = [Float](repeating: 0, count: rows * 256)
		for i in 0 ..< rows * 8 {
			let row = i / 8
			let e = Int(ids[i])
			values[row * 256 + e] = Float(2.0 + Double((i * 7 + seed) % 5) * 0.1)
		}
		let logits = MLXArray(values, [rows, 256]).asType(.bfloat16)
		return [x] + banks + [logits]
	}

	private static func matches(
		_ l: Launches, _ stock: ([MLXArray]) -> [MLXArray], _ banks: [[MLXArray]], rows: Int
	) throws -> Bool {
		let routes: [Route] = [.copy, .random, .same, .singles, .mixed]
		for (i, b) in banks.enumerated() {
			for (j, route) in routes.enumerated() {
				for (m, scale) in [Float(1), 4, 0.05, 1e-36].enumerated() {
					let a = frontInputs(
						b, rows: rows, route: route,
						seed: 0x4746_4300 + 64 * i + 8 * j + m, scale: scale)
					let want = stock(a)
					guard let got = run(l, a),
						try Qwen4ExpExpertFront.matches(want, got)
					else { return false }
				}
			}
		}
		return true
	}

	// MARK: - Shared expert, four tokens per weight read

	// One SIMD group decodes four gate rows and four up rows once and applies
	// them to four tokens. Its 32 sums end one per lane. Products, their order
	// and the butterfly are the stock tile's. The last tile is the gate logit.
	private static let sharedFourHeader = """

template <typename T>
__attribute__((always_inline)) inline void gf_shared_four(
    const device T* x, const device uint* w_g, const device T* s_g, const device T* b_g,
    const device uint* w_u, const device T* s_u, const device T* b_u,
    device T* y, uint tile, uint t0, uint lane) {
  const uint r0 = 4u * tile;
  float acc[32] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < 2048u; k += 256u) {
    const uint col = k + 8u * lane;
    float4 u[4], v[4];
    float sm[4];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 4; ++t) {
      const uint4 pk = *(const device uint4*)(x + size_t(t0 + uint(t)) * 2048u + col);
      u[t] = float4(as_type<vec<T, 4>>(pk.xy));
      v[t] = float4(as_type<vec<T, 4>>(pk.zw));
      float s = 0.0f;
      _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += u[t][j];
      _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += v[t][j];
      sm[t] = s;
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 8; ++r) {
      const bool up = r >= 4;
      const uint row = r0 + uint(r & 3), g = row * 16u + (col >> 7u);
      const uint2 pw = uint2(*(const device packed_uint2*)(
          (up ? w_u : w_g) + row * 512u + (col >> 2u)));
      const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
      const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
      const float sc = float((up ? s_u : s_g)[g]), bi = float((up ? b_u : b_g)[g]);
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < 4; ++t) {
        float q = 0.0f;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += u[t][j] * lof[j];
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += v[t][j] * hif[j];
        acc[8 * t + r] += sc * q + sm[t] * bi;
      }
    }
  }
  const float own = Qwen4LaneHalve<32, 1>::run(acc, lane);
  const float other = simd_shuffle_xor(own, ushort(4));
  if ((lane & 4u) == 0u) {
    const T g = T(own);
    const T sv = Qwen4SharedSigmoid()(g);
    const T gv = g * sv;
    y[size_t(t0 + (lane >> 3u)) * 512u + r0 + (lane & 3u)] = gv * T(other);
  }
}
"""

	/// `DARKBLOOM_QWEN4_SHARED_FOUR_BESIDE_FRONT=0`: the standalone tiles run beside the route, and the routed front waits for them.
	static let besideFront = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SHARED_FOUR_BESIDE_FRONT")

	/// The shared expert's tiles for a front of routed experts only. They take the route's ids as a last input and do not read them:
	/// MLX then sets its barrier before these tiles, and they run beside the routed front.
	static func standaloneSharedFourLaunch(rows: Int) -> Launch? {
		guard sharedFourEnabled, let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
		return sharedFourLaunch(rows: rows, header: base + "\n" + Qwen4ExpLaneSums.header, after: besideFront)
	}

	// A SIMD group still scores four tokens against four gate/up pairs.
	// Stripe four consecutive row tiles across the token groups. Each of
	// the final jobs scores just one of the gate logits.
	static func streamedShared(rows: Int) -> Launch? {
		guard sharedFourEnabled, rows > 0, rows % 8 == 0,
			let base = Qwen4ExpExpertFront.wideGroupedHeader() else { return nil }
		let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
		let kernel = MLXFast.metalKernel(
			name: "qwen4_wide_group_front_shared_stream",
			inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
			outputNames: ["y", "yl"],
			source: """
const uint lane = thread_index_in_simdgroup;
const uint job = threadgroup_position_in_grid.z * 8u + simdgroup_index_in_threadgroup;
constexpr uint gateJobs = 32u * uint(W);
if (job < gateJobs) {
  const uint tile = (job / uint(W)) * 4u + job % 4u;
  const uint t0 = (job % uint(W)) & ~3u;
  gf_shared_four<T>(x, w_g, s_g, b_g, w_u, s_u, b_u, y, tile, t0, lane);
} else {
  const uint t = job - gateJobs;
  float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
      x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
  const float r = simd_sum(logit[0]);
  if (lane == 0) { yl[t] = T(r); }
}
""",
			header: base + "\n" + Qwen4ExpLaneSums.header + sharedFourHeader,
			ensureRowContiguous: true)
		return kernel.prepare(
			template: [("T", DType.bfloat16), ("PPT2", packs), ("W", rows)],
			grid: (256, 1, 33 * rows / 8), threadGroup: (256, 1, 1),
			outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
	}

	private static func sharedFourLaunch(rows: Int, header: String, after: Bool = false) -> Launch? {
		guard sharedFourEnabled, rows % 4 == 0 else { return nil }
		let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
		let kernel = MLXFast.metalKernel(
			name: "qwen4_wide_group_front_shared4" + (after ? "_after" : ""),
			inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"] + (after ? ["ids"] : []),
			outputNames: ["y", "yl"],
			source: """
const uint tile = threadgroup_position_in_grid.z;
const uint t0 = threadgroup_position_in_grid.y * 4u;
const uint lane = thread_index_in_simdgroup;
if (tile < 128u) {
  gf_shared_four<T>(x, w_g, s_g, b_g, w_u, s_u, b_u, y, tile, t0, lane);
} else {
  for (uint t = t0; t < t0 + 4u; ++t) {
    float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
        x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
    const float r = simd_sum(logit[0]);
    if (lane == 0) { yl[t] = T(r); }
  }
}
""",
			header: header + sharedFourHeader, ensureRowContiguous: true)
		return kernel.prepare(
			template: [("T", DType.bfloat16), ("PPT2", logitPacks)],
			grid: (32, rows / 4, 129), threadGroup: (32, 1, 1),
			outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
	}

	static func sum8Variant(_ plan: Launches, sg: Int) -> Launches? {
		let rows = plan.rows
		guard sg == 4 || sg == 8, let base = Qwen4ExpExpertFront.wideGroupedHeader(),
			let sh8 = sharedFourSum8Launch(
				rows: rows, sg: sg, header: base + "\n" + Qwen4ExpLaneSums.header)
		else { return nil }
		var candidate = plan
		candidate.prep = prepSum8Kernel.prepare(
			template: [("T", DType.bfloat16)],
			grid: (128, rows, 1), threadGroup: (128, 1, 1),
			outputShapes: [[1, rows, 2048], [rows, 128], [rows, 256]],
			outputDTypes: [.bfloat16, .float32, .float32])
		candidate.sharedFourSum8 = sh8
		return candidate
	}

	private static let sharedFourSum8Header = """

template <typename T>
__attribute__((always_inline)) inline void gf_shared_four_sum8(
    const device T* x, const device float* sums8,
    const device uint* w_g, const device T* s_g, const device T* b_g,
    const device uint* w_u, const device T* s_u, const device T* b_u,
    device T* y, uint tile, uint t0, uint lane) {
  const uint r0 = 4u * tile;
  float acc[32] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < 2048u; k += 256u) {
    const uint col = k + 8u * lane;
    float4 u[4], v[4];
    float sm[4];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 4; ++t) {
      const size_t off = size_t(t0 + uint(t)) * 2048u + col;
      const uint4 pk = *(const device uint4*)(x + off);
      u[t] = float4(as_type<vec<T, 4>>(pk.xy));
      v[t] = float4(as_type<vec<T, 4>>(pk.zw));
      sm[t] = sums8[off >> 3u];
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 8; ++r) {
      const bool up = r >= 4;
      const uint row = r0 + uint(r & 3), g = row * 16u + (col >> 7u);
      const uint2 pw = uint2(*(const device packed_uint2*)(
          (up ? w_u : w_g) + row * 512u + (col >> 2u)));
      const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
      const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
      const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
      const float sc = float((up ? s_u : s_g)[g]), bi = float((up ? b_u : b_g)[g]);
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < 4; ++t) {
        float q = 0.0f;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += u[t][j] * lof[j];
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) q += v[t][j] * hif[j];
        acc[8 * t + r] += sc * q + sm[t] * bi;
      }
    }
  }
  const float own = Qwen4LaneHalve<32, 1>::run(acc, lane);
  const float other = simd_shuffle_xor(own, ushort(4));
  if ((lane & 4u) == 0u) {
    const T g = T(own);
    const T sv = Qwen4SharedSigmoid()(g);
    const T gv = g * sv;
    y[size_t(t0 + (lane >> 3u)) * 512u + r0 + (lane & 3u)] = gv * T(other);
  }
}
"""

	private static func sharedFourSum8Launch(rows: Int, sg: Int, header: String) -> Launch? {
		guard sharedFourEnabled, sharedSum8Enabled, rows % 4 == 0, 128 % sg == 0 else { return nil }
		let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
		let blocks = 128 / sg
		let kernel = MLXFast.metalKernel(
			name: "qwen4_wide_group_front_shared4_sum8_sg\(sg)",
			inputNames: ["x", "sums8", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l"],
			outputNames: ["y", "yl"],
			source: """
const uint z = threadgroup_position_in_grid.z;
const uint sg_idx = simdgroup_index_in_threadgroup;
const uint t0 = threadgroup_position_in_grid.y * 4u;
const uint lane = thread_index_in_simdgroup;
if (z < \(blocks)u) {
  gf_shared_four_sum8<T>(x, sums8, w_g, s_g, b_g, w_u, s_u, b_u, y,
      z * \(sg)u + sg_idx, t0, lane);
} else if (sg_idx == 0u) {
  for (uint t = t0; t < t0 + 4u; ++t) {
    float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qwen4_qmv_rows<T, 8, 64, PPT2, 2048, 1>(
        x + size_t(t) * 2048u, w_l, s_l, b_l, 0, lane, logit);
    const float r = simd_sum(logit[0]);
    if (lane == 0) { yl[t] = T(r); }
  }
}
""",
			header: header + sharedFourSum8Header, ensureRowContiguous: true)
		return kernel.prepare(
			template: [("T", DType.bfloat16), ("PPT2", logitPacks)],
			grid: (32, (rows / 4) * sg, blocks + 1), threadGroup: (32, sg, 1),
			outputShapes: [[1, rows, 512], [1, rows, 1]], outputDTypes: [.bfloat16, .bfloat16])
	}

	// MARK: - Kernel

	// Each SIMD group owns one packet of at most four slots
	// of one expert, two gate rows and the matching two up rows. Packets of one,
	// two and up to four slots run their own code: a short packet pays for its
	// own slots only, and no slot is tested inside the loops. The weight words
	// are read once per packet and decoded four columns at a time, so a SIMD
	// group keeps four activations per slot live instead of sixteen; wider
	// passes spill on the M5 and lose to the stock front. `xs` holds the
	// activations divided by the nibble scales 1, 16, 256 and 4096 (exact in
	// bfloat16: only the exponent changes) and `sums` the 16-column sums of the
	// stock loader. Products and sums are `pair_qdot4`'s, in its order.
	static let packetHeader = """
template <typename T, int C, bool FRACTION = false>
__attribute__((always_inline)) inline void gf_packet(
    const device T* xs, const device float* sums, const device uint32_t* w_r,
    const device T* s_r, const device T* b_r, const thread uint* sl, uint cnt,
    uint base, uint out_row, uint lane, device T* yr) {
  constexpr uint N = 512u, K = 2048u;
  // A three-slot packet uses twelve dot products. Only the final
  // butterfly is padded, keeping its lane order and first 12 owners.
  constexpr int PAD = C == 3 ? 16 : 4 * C;
  #if defined(GF_TURN)
  // A lane has gate and up in the other order where it ends with an up, and with four slots the slots in the order that puts its own
  // first. Each step of the sums below still adds the same two numbers.
  const uint side = lane & 2u, turn = C == 4 ? (lane >> 2) & 3u : 0u;
  #else
  constexpr uint side = 0u, turn = 0u;
  #endif
  float acc[PAD] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < K; k += 512u) {
    float q[4 * C] = {}, sum[C];
    uint2 pw[4];
    #if defined(GF_FOUR_ROWS)
    const uint unit = (tile_id * 4u + (k >> 9)) * 32u + lane;
    const uint4 gates = *(const device uint4*)(w_r + unit * 8u);
    const uint4 ups = *(const device uint4*)(w_r + unit * 8u + 4u);
    pw[0] = gates.xy; pw[1] = gates.zw; pw[2] = ups.xy; pw[3] = ups.zw;
    #else
    _Pragma("clang loop unroll(full)")
    for (uint a = 0; a < 4u; ++a) {
      const uint row = base + (a & 1u) + ((a ^ side) >> 1) * N;
      #if defined(GF_WORDS)
      pw[a] = *(const device uint2*)(w_r + uint(row) * 256u + (k >> 3) + lane * 2u);
      #else
      pw[a] = uint2(*(const device packed_uint2*)(
          w_r + uint(row) * 256u + (k >> 3) + lane * 2u));
      #endif
    }
    #endif
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < uint(C); ++j)
      sum[j] = sums[(sl[j ^ turn] >> 3u) * 128u + (k >> 4) + lane];
    #if defined(GF_BOTH_WORDS)
    float4 xa[2][C], xb[2][C];
    _Pragma("clang loop unroll(full)")
    for (uint widx = 0u; widx < 2u; ++widx) {
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < uint(C); ++j) {
        const uint4 eight = *(const device uint4*)(xs + uint(sl[j ^ turn] >> 3u) * K + k + lane * 16u + widx * 8u);
        xa[widx][j] = float4(as_type<vec<T, 4>>(eight.xy));
        xb[widx][j] = float4(as_type<vec<T, 4>>(eight.zw));
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint a = 0; a < 4u; ++a) {
      _Pragma("clang loop unroll(full)")
      for (uint widx = 0u; widx < 2u; ++widx) {
        thread const float4* xv0 = xa[widx];
        thread const float4* xv1 = xb[widx];
    #else
    _Pragma("clang loop unroll(full)")
    for (uint widx = 0u; widx < 2u; ++widx) {
      float4 xv0[C], xv1[C];
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < uint(C); ++j) {
        const uint bx = uint(sl[j ^ turn] >> 3u) * K + k + lane * 16u + widx * 8u;
        #if defined(GF_WORDS)
        const uint4 eight = *(const device uint4*)(xs + bx);
        xv0[j] = float4(as_type<vec<T, 4>>(eight.xy));
        xv1[j] = float4(as_type<vec<T, 4>>(eight.zw));
        #else
        xv0[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx))));
        xv1[j] = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(xs + bx + 4u))));
        #endif
      }
      _Pragma("clang loop unroll(full)")
      for (uint a = 0; a < 4u; ++a) {
    #endif
        const uint w = pw[a][widx];
        float4 wd0, wd1;
        if constexpr (FRACTION) {
          const ushort2 pair = as_type<ushort2>(w);
          const ushort4 sh = ushort4(0, 4, 8, 12);
          wd0 = float4(as_type<half4>((ushort4(pair.x) >> sh) & ushort4(15)));
          wd1 = float4(as_type<half4>((ushort4(pair.y) >> sh) & ushort4(15)));
        } else {
          const half2 da = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          const half2 db = as_type<half2>((w & 0x00F000F0u) | 0x64006400u) - half2(1024.0h);
          const half2 dc = half2(as_type<ushort2>(w & 0x0f000f00u));
          const half2 dd = half2(as_type<ushort2>(w & 0xf000f000u));
          wd0 = float4(float(da.x), float(db.x), float(dc.x), float(dd.x));
          wd1 = float4(float(da.y), float(db.y), float(dc.y), float(dd.y));
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < uint(C); ++j) {
          q[4u * j + a] += (xv0[j].x * wd0.x + xv0[j].y * wd0.y + xv0[j].z * wd0.z + xv0[j].w * wd0.w);
          q[4u * j + a] += (xv1[j].x * wd1.x + xv1[j].y * wd1.y + xv1[j].z * wd1.z + xv1[j].w * wd1.w);
        }
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint a = 0; a < 4u; ++a) {
      const uint row = base + (a & 1u) + ((a ^ side) >> 1) * N;
      const uint g = row * 32u + (lane >> 2) + (k >> 6);
      const float sc = float(s_r[g]), bi = float(b_r[g]);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < uint(C); ++j)
        acc[4u * j + a] += (FRACTION ? sc * 0x1p24f : sc) * q[4u * j + a] + sum[j] * bi;
    }
  }
  // Lane 4j + a ends with the sum of output a (gate, gate, up, up) of slot j.
  const float s = qwen4_lane_sum<PAD>(acc, lane ^ side ^ (turn << 2));
  const T a = T(s);
  const T b = T(simd_shuffle_down(s, ushort(2)));
  const uint j = lane >> 2, o = lane & 3u;
  if (j < cnt && o < 2u) {
    const T sv = Qwen4SharedSigmoid()(a);
    const T v = a * sv;
    yr[uint(sl[j]) * N + out_row + o] = v * b;
  }
}

"""

	static let projSource = """
const uint lane = thread_index_in_simdgroup;
// Inside each complete band, cycle through packets for each
// TILE_RUN row tiles. Each (packet, tile) is still visited once.
constexpr uint B = uint(BAND);
constexpr uint TILES = 256u / uint(SG), F = uint(TILE_RUN);
const uint tid = threadgroup_position_in_grid.z;
const uint p = (tid / (B * TILES)) * B + (tid / F) % B;
const uint v = ((tid / (B * F)) % (TILES / F)) * F + tid % F;
const uint z = p * 256u + v * uint(SG) + simdgroup_index_in_threadgroup;
const uint tiles = 256u;
const uint job = z / tiles, tile = z % tiles;
if (job >= job_count[0]) return;
const uint info = jobs[job], cnt = info & 255u, packed_slots = slots[job];
const uint out_row = tile * 2u, base = (info >> 8) * 1024u + out_row;
uint sl[4];
_Pragma("clang loop unroll(full)")
for (uint j = 0; j < 4u; ++j) sl[j] = (packed_slots >> (8u * j)) & 255u;
#if defined(GF_FRAC)
// The uncommon path keeps the original x scaling. Process one
// token at a time so the fallback needs only four accumulators.
if (__builtin_expect(outside[0] != 0u, 0)) {
  _Pragma("clang loop unroll(disable)")
  for (uint j = 0u; j < cnt; ++j)
    gf_packet<T, 1>(xs, sums, w_r, s_r, b_r, sl + j, 1u, base, out_row, lane, yr);
} else {
  if (cnt == 4u) {
    gf_packet<T, 4, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
  } else if (cnt == 3u) {
    gf_packet<T, 3, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
  } else if (cnt == 2u) {
    gf_packet<T, 2, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
  } else {
    gf_packet<T, 1, true>(raw, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
  }
}
#else
if (cnt == 4u) {
  gf_packet<T, 4>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
} else if (cnt == 3u) {
  gf_packet<T, 3>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
} else if (cnt == 2u) {
  gf_packet<T, 2>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
} else {
  gf_packet<T, 1>(xs, sums, w_r, s_r, b_r, sl, cnt, base, out_row, lane, yr);
}
#endif
"""
}
