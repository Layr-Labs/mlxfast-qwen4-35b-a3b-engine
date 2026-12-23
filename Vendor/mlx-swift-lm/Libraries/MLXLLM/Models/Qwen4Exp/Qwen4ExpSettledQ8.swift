// Copyright © 2026 Eigen Labs.
//
// The output projections (4096 -> 2048, 8-bit) of the GDN and the attention, the GDN input projection (2048 -> 12352, 8-bit) and the attention
// query (2048 -> 8192, 8-bit) in a wide window on the GPU's matrix units, with the engine's bits.
//
// The matrix units add in another order than the engine, so their FP32 result can differ from the engine's. The product also forms a bound D
// on that difference. An output is settled if v - D and v + D round to the same bf16. The others are formed again in the engine's order: on real
// inputs 7 to 16 % of a GDN output's (median 10 %), 10 to 23 % of an attention output's (median 14 %) and 3 to 4 % of a GDN input's and a query's.
//
// The input is one product and two such passes: q, k, the gates and v first, z after them beside the recurrence, which does not read it.
// At 24 rows it is one launch behind the rows' own: each threadgroup forms its open outputs again itself, while their codes are near.
// The query and its gate are one product and one pass, with the launches for the attention's keys beside the rows and the product.
//
// From `0d35f03a` (akki-rock05): the bound as row factors times column factors on the matrix units, and the argument that a product added in
// any order loses at most one spacing for each value off that grid. From main: z's pass beside the recurrence.
//
// Measured, not proved: that the units round to nearest, which half a spacing a loss needs. `Qwen4ExpAccelQ8.nearest32` measures it at load;
// without it nothing here serves.
//
// A layer's branch goes into `hyper + branch * injection` and nowhere else. Where both ends of an open output's interval give the same
// residual in all four streams, that output is not formed again (`Sink`): 38 to 76 % of the open ones on real inputs, 65 % at the median.
//
// At 24 rows an output can be served in the input's one launch (`DARKBLOOM_QWEN4_OUT_ABSORB_24=1`). As built it is not: the present kernel serves.
//
// The gate half of a query goes through the output gate's sigmoid and nowhere else. On bf16 that sigmoid never falls (checked at load, for every
// number), so where both ends of an open gate's interval have the same one, the exact gate has it too and is not formed again.
//
// `DARKBLOOM_QWEN4_OUT_ABSORB=0` keeps every branch exact, `DARKBLOOM_QWEN4_GATE_ABSORB=0`
// every gate.
// `DARKBLOOM_QWEN4_SETTLED_GDN_OUT=0` turns the outputs off, `DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT=0` only the attention's, and
// `DARKBLOOM_QWEN4_SETTLED_GDN_IN=0` the input, `DARKBLOOM_QWEN4_SETTLED_GDN_IN_24=0` only its 24 rows, `DARKBLOOM_QWEN4_SETTLED_QUERY=0`
// the query, `DARKBLOOM_QWEN4_SETTLED_QUERY_24=0` only its 24 rows. Load log: `[qwen4-settled-q8]`.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpSettledQ8 {
	typealias Launch = MLXFast.MLXFastKernel.Launch
	typealias Bank = Qwen4ExpWideWindow.MatrixBank
	typealias Beside = Qwen4ExpAccelQ8.Beside

	static let widths = [104, 128]
	/// In one launch: the input and the query. An output has twice the columns, few tiles and 10 % open: the present kernels serve it, unless
	/// `smallAbsorbEnabled` is set.
	static let small = 24
	/// Where z of the recurrence's input is made at 24 rows. 0: with q, k and v. 1: beside the launch that makes the tape. 2: beside the recurrence.
	/// Only the gated norm reads z, and both of those launches leave cores idle.
	static let smallZPlace = Int(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_SMALL_Z"] ?? "") ?? 0
	/// The open values of a tile at 24 rows are cut into four equal runs, output after output, and the first SIMD group keeps its node in registers.
	/// Same values, same order of additions. `DARKBLOOM_QWEN4_SETTLED_EVEN_24=0`: one after the other in turn, all nodes in threadgroup memory.
	private static let even = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EVEN_24")
	private static let smallEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN_24")
	/// The query at 24 rows in that one launch too, in the checkpoint's order (from `fe3935ed`, akki-rock05).
	private static let smallQueryEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY_24")
	/// It also serves where the keys run beside the query at 24 rows (from `d7ebf452`, obra). `DARKBLOOM_QWEN4_SETTLED_QUERY_24_BESIDE=0`: not there.
	private static let smallQueryBeside = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY_24_BESIDE")

	/// One projection.
	struct Shape {
		let name: String, k: Int, n: Int
		/// Ends the names of the kernels that read `column`.
		var label = ""
		/// Neighbouring groups of 64 columns that share their factors. More make the product shorter and leave more outputs open.
		let join: Int
		/// Tiles of 16 rows a threadgroup of the product, by width: two, or all seven at 104 rows, where that is faster for the input.
		let tiles: [Int: Int]
		/// Metal: the checkpoint's row of output o.
		let column: String
		/// The outputs formed again together, in words of 32, and the rows a threadgroup of that pass takes.
		let passes: [Range<Int>], together: Int
		/// By pass: how many outputs share a list of the open ones (`againListSource`); 0: `againSource`, better with few of them.
		let lists: [Int]
		let enabled: Bool

		var groups: Int { k / 64 }  // groups of 64 columns
		/// Factors of a row or an output: four for every `join` groups, a multiple of 16.
		var factors: Int { 4 * groups / join }
		/// Codes less 128 in blocks, scales and biases by block, the column factors: 9.0 MiB for the output, 26.4 for the input, 17.5 for the query.
		var tableBytes: Int { n * k + coefficients * 2 + n * factors * 2 }
		/// With `pairs` a second copy lies behind the first, for the lists: scale and bias as one word a group, in the checkpoint's order of outputs.
		var paired: Bool { Qwen4ExpSettledQ8.pairs && lists.contains { $0 > 0 } }
		var coefficients: Int { n * groups * (paired ? 4 : 2) }
	}
	/// From `ed008708` (spariev): the lists read scale and bias as one word, four groups at a time. `DARKBLOOM_QWEN4_SETTLED_PAIRS=0`: from the
	/// checkpoint's two arrays, one value at a time.
	private static let pairs = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_PAIRS")
	private static let shared = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LISTS")
	/// From `fe3935ed` (akki-rock05): the SIMD groups of a list take its entries in turn instead of by a shared counter, and fewer outputs share
	/// a list. `DARKBLOOM_QWEN4_SETTLED_LIST_TURNS=0`: the counter.
	private static let turns = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_TURNS")
	/// From `133958f7` (akki): the list of open outputs from prefix counts of the mask's words instead of counts shared by the SIMD groups.
	/// Serves once every layer gives the same bits with it. `DARKBLOOM_QWEN4_SETTLED_LIST_COUNTS=0`: no.
	private static let prefixCounts = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_COUNTS")
	/// The input's last outputs (z) from lists too, four at a time. Serves after the same check. `DARKBLOOM_QWEN4_SETTLED_LIST_LAST=0`: one at a time.
	private static let listLast = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_LAST")
	/// From `ed83fcf2` (ercumentyildirim): the bound charges what can round, not every step that might (`STEPS` in `rowsSource`): 2, the octet sum
	/// times b; 1, the steps of an octet, too, which takes the rows pass longer and pays for the shared down alone. Serves after the same check.
	/// `DARKBLOOM_QWEN4_SETTLED_ROUNDING_STEPS=0`: neither; `all`: both for every projection.
	static func roundingSteps(both: Bool = false) -> Int {
		switch (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_ROUNDING_STEPS"] ?? "1").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
		case "0", "false", "off", "no": 0
		case "all": 3
		default: both ? 3 : 2
		}
	}
	/// From `ed83fcf2` (ercumentyildirim): lists of 1,024 outputs for the input's first pass and the query, 2 to 3 % of whose outputs are open, so
	/// that a turn is fuller and the row is copied less often. Serves after the same check. `DARKBLOOM_QWEN4_SETTLED_LONG_LISTS=0`: 512 and 256.
	private static let longLists = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LONG_LISTS")
	/// The lists read x and its octet sums where they are instead of a copy in threadgroup memory; the output's lists at 104 rows are half as long
	/// then. Serves after the same check. `DARKBLOOM_QWEN4_SETTLED_LIST_DIRECT=0`: the copy.
	private static let listDirect = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_DIRECT")
	/// From `ed83fcf2` (ercumentyildirim): the input's last outputs (z) from a product of their own beside the first pass, whose outputs the
	/// recurrence needs first. Serves after the same check. z's product goes ahead of the first pass, as in `3be1951b` (ercumentyildirim).
	/// `DARKBLOOM_QWEN4_SETTLED_Z_PRODUCT=0`: one product; `1`: the first pass ahead; `3`: beside the recurrence, with its pass behind it.
	private static let zProduct = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_Z_PRODUCT"] ?? "2").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	/// From `aae7e4d9` (spariev): the product's sums in registers instead of threadgroup memory, for the query at 128 rows with four SIMD groups a
	/// threadgroup. Serves after the same check. Inside one load a round of 104 rows took 0.10 ms more with it for the output there, one SIMD group a
	/// threadgroup, so that is off by default. `DARKBLOOM_QWEN4_SETTLED_REGISTERS=0`: neither; `1`: both; `out` or `query`: that one alone.
	private static let registers =
		(Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_REGISTERS"] ?? "query").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
	/// The same for the input's first product at 128 rows, whose threadgroups are four SIMD groups with a tile each. Serves after the same check.
	/// `DARKBLOOM_QWEN4_SETTLED_REGISTERS_IN=0`: its finished nodes wait in threadgroup memory.
	private static let nodesFirst = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_REGISTERS_IN")
	/// The input's first product in threadgroups of four tiles counted straight through, the last ones lighter (`LightGroups`), so that the busiest
	/// core gets 46 tiles instead of 49 at 104 rows and 52 instead of 54 at 128. Same tiles, same steps. Serves after the same check.
	/// `DARKBLOOM_QWEN4_SETTLED_LIGHT_GROUPS=0`: seven or two tiles of one word a threadgroup.
	private static let lightGroups = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIGHT_GROUPS")
	/// z's own product at 104 rows with four tiles of one word a threadgroup, then the word's other three, in place of all seven. Same tiles, same steps.
	/// Serves after the same check. `DARKBLOOM_QWEN4_SETTLED_Z_FOURS=0`: seven.
	private static let zFours = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_Z_FOURS")
	/// The same at 128 rows: 256 threadgroups of four tiles of one word in place of 512 of two. `DARKBLOOM_QWEN4_SETTLED_Z_FOURS_128=0`: two.
	private static let zFours128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_Z_FOURS_128")
	/// The lists write their open outputs into the product's array and copy no other one: the product has made those. By projection, the input's
	/// two passes each by itself. Each serves after the same check, against the present kernels, which have arrays of their own.
	/// `DARKBLOOM_QWEN4_SETTLED_PLACE_IN=0`, `_Z=0`, `_OUT=0`, `_QUERY=0`: an array of its own for that list.
	private static let placeIn = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_PLACE_IN")
	private static let placeZ = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_PLACE_Z")
	private static let placeOut = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_PLACE_OUT")
	private static let placeQuery = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_PLACE_QUERY")
	static let output = Shape(
		name: "out", k: 4096, n: 2048, join: 2, tiles: [104: 2, 128: 2], column: "(o)", passes: [0 ..< 64], together: 8,
		lists: [shared ? (turns ? 256 : 512) : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_OUT"))
	/// `DARKBLOOM_QWEN4_SETTLED_QSA_OUT=0` leaves the attention output to the present kernel, as the older name does.
	private static let attention =
		Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QSA_OUT") && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_ATTENTION_OUT")
	/// Outputs in the order q and k (4096), gates (64), v (4096), z (4096); the checkpoint has the gates last.
	static let input = Shape(
		name: "GDN in", k: 2048, n: 12_352, label: "_in", join: 4, tiles: [104: 7, 128: 2], column: "((o) < 4096u ? (o) : ((o) < 4160u ? (o) + 8192u : (o) - 64u))",
		passes: [0 ..< 258, 258 ..< 386], together: 1, lists: [shared ? (turns ? 512 : 1024) : 0, 0],
		enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_GDN_IN"))
	/// Outputs in the order query (4096), gate (4096); in the checkpoint each head's 512 are 256 of the one, then 256 of the other.
	static let query = Shape(
		name: "query", k: 2048, n: 8192, label: "_query", join: 4, tiles: [104: 7, 128: 2],
		column: "(((o) & 4095u) * 2u - ((o) & 255u) + ((o) >> 12u) * 256u)", passes: [0 ..< 256], together: 1, lists: [shared ? (turns ? 256 : 1024) : 0],
		enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_QUERY"))
	/// The same with a product and a pass for each half, the query, then the gate, which neither the attention's keys nor its scores read; at 104 rows
	/// in smaller threadgroups, for the scores' launch to find room between them.
	private static let queryHalves = Shape(
		name: query.name, k: query.k, n: query.n, label: query.label, join: query.join, tiles: [104: 4, 128: 2], column: query.column,
		passes: [0 ..< 128, 128 ..< 256], together: query.together, lists: query.lists + query.lists, enabled: query.enabled)
	/// The attention's keys, values and index keys (512, 512 and 128 outputs, in that order) behind the query's rows pass. From `3519697f`
	/// (joshuaswarren), there with a race; here they serve once every layer has the bits of the key fragments, which `DARKBLOOM_QWEN4_SETTLED_KVI=0` keeps.
	static let attentionKeys = Shape(
		name: "keys", k: 2048, n: 1152, label: "_keys", join: 4, tiles: [104: 2, 128: 2], column: "(o)", passes: [0 ..< 36], together: 1,
		lists: [shared ? 256 : 0], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_KVI"))
	/// The per-layer embedding's keys (4 x 2048 outputs) and values (2048) as one product and one list pass with an array for each, in place of
	/// their two projections. From `f33ad452` (iwantaname21), there with a race; here it serves at 104 and 128 rows once the layer has the present
	/// bits. `DARKBLOOM_QWEN4_SETTLED_EMBEDDING=0`: the two launches.
	static let embedding = Shape(
		name: "embedding", k: 2048, n: 10_240, label: "_embedding", join: 4, tiles: [104: 7, 128: 2], column: "(o)", passes: [0 ..< 320], together: 1,
		lists: [256], enabled: Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_EMBEDDING") && shared && pairs)
	private static let embeddingKeys = 8192

	// MARK: What the residual absorbs

	// From `5cb72574` (akki-rock05), there with a race; here it serves once every layer's residuals have the engine's bits.
	private static let absorbEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB")
	private static let smallAbsorbEnabled = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_OUT_ABSORB_24"] == "1"
	/// Lists of 256 that read the row in place for the 128-row residual too, as at 104 rows. `DARKBLOOM_QWEN4_OUT_DIRECT_128=0`: lists of 512 and a copy.
	/// From submission 7427d922-1402-4e12-9fdc-936f59fb3e10 (patternrecognition9-del).
	private static let directOutput = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_DIRECT_128")
	/// How many outputs share a list when most of the open ones are absorbed (`DARKBLOOM_QWEN4_OUT_ABSORB_SPAN=256`: twice as many lists).
	private static let absorbSpan = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_OUT_ABSORB_SPAN"] == "256" ? 256 : 512

	/// The absorbing product at 128 rows with the eight tiles of a threadgroup beside each other, along the outputs, in place of two below each other:
	/// a SIMD group a tile as before, the same steps. Serves after the same check. `DARKBLOOM_QWEN4_OUT_ABSORB_ACROSS=0`: two below each other.
	private static let absorbAcross = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB_ACROSS")

	/// Its lists at 128 rows two open outputs a turn, not four: few are left open, so a turn of four is seldom full. Serves after the same check.
	/// `DARKBLOOM_QWEN4_OUT_ABSORB_TWOS=0`: four.
	private static let absorbTwos = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB_TWOS")
	/// The same at 104 rows. `DARKBLOOM_QWEN4_OUT_ABSORB_TWOS_104=0`: four.
	private static let absorbTwos104 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB_TWOS_104")

	/// The absorbing product at 104 rows with a fourth SIMD group for every three tiles, which forms the last of the four nodes of each: all of them
	/// still fit on the cores at once, and the longest chain is 48 turns, not 64. The additions are the same; the sizes in the bound are added up in
	/// another order. Serves after the same check. `DARKBLOOM_QWEN4_OUT_ABSORB_HELPED=0`: a SIMD group a tile.
	private static let absorbHelped = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB_HELPED")
	/// At 128 rows an eighth SIMD group for every seven tiles, for the second half of that node: 56 turns. The node is one sum more, and the bound has it.
	/// Serves after the same check. `DARKBLOOM_QWEN4_OUT_ABSORB_HELPED_128=0`: eight tiles across.
	private static let absorbHelped128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_OUT_ABSORB_HELPED_128")

	/// The absorbing product's operands taken by hand at fixed distances (`nearProduct`), at 104 and 128 rows. Serves after the same check.
	/// `DARKBLOOM_QWEN4_SETTLED_NEAR_OUT=0`: by the tensors' own reads.
	private static let nearOut = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_NEAR_OUT")
	/// The same for the input's first product. `DARKBLOOM_QWEN4_SETTLED_NEAR_IN=0`: by the tensors' own reads.
	private static let nearIn = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_NEAR_IN")
	/// And for z's product at 104 and 128 rows. `DARKBLOOM_QWEN4_SETTLED_NEAR_Z=0`: by the tensors' own reads; `=128`: there alone.
	private static let nearZ = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_NEAR_Z")
	private static let nearZ104 = nearZ && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_NEAR_Z"]?.trimmingCharacters(in: .whitespacesAndNewlines) != "128"
	/// The products of the input and of the absorbing output read x itself, and their rows pass makes no copy of it (`flatReads`). From submission
	/// 9fea0fb0 (iwantaname21). Each serves after the same check. `DARKBLOOM_QWEN4_SETTLED_FLAT_OUT=0`, `DARKBLOOM_QWEN4_SETTLED_FLAT_IN=0`: the copy.
	private static let flatOutput = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_FLAT_OUT")
	private static let flatInput = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_FLAT_IN")
	/// And for the two products of the attention's query and gate, as in `b96c38af`. `DARKBLOOM_QWEN4_SETTLED_NEAR_QUERY=0`, `DARKBLOOM_QWEN4_SETTLED_NEAR_GATE=0`.
	private static let nearQuery = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_NEAR_QUERY")
	private static let nearGate = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_NEAR_GATE")
	/// Leaner texts of `nearProduct` (`leanTexts`), each after its own check at load. `DARKBLOOM_QWEN4_LEAN_<LAUNCH>_<ROWS>=0`: `nearProduct` there.
	private static let leanIn104 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_IN_104")
	private static let leanIn128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_IN_128")
	private static let leanZ104 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_Z_104")
	private static let leanZ128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_Z_128")
	private static let leanKeys104 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_KEYS_104")
	private static let leanKeys128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_KEYS_128")
	private static let leanOut104 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_OUT_104")
	private static let leanGate128 = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_LEAN_GATE_128")
	/// At 24 rows a lane works out four addresses for an open output and finds all of its steps at fixed distances from them. Serves after the
	/// same check. `DARKBLOOM_QWEN4_SETTLED_FIXED_24=0`: an address for every load.
	private static let fixedSmall = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_FIXED_24")
	/// The operands of the one launch at 24 rows taken by hand (`smallByHand`): the query with the gate, and the attention's keys and values. Serves
	/// after the same check where `DARKBLOOM_QWEN4_SETTLED_NEAR_24=1` asks for it; otherwise by the tensors' own reads, which are no slower here.
	private static let nearSmall = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_NEAR_24"] == "1"
	/// The same for the input with z: `DARKBLOOM_QWEN4_SETTLED_NEAR_IN_24=1`.
	private static let nearSmallIn = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SETTLED_NEAR_IN_24"] == "1"
	/// The open outputs of the one launch at 24 rows from a list, in turn (`smallListed`): input, query with gate, keys and values. Serves after the
	/// same check. `DARKBLOOM_QWEN4_SETTLED_LIST_24=0`: four runs of them, each looked up in the marks.
	private static let listSmall = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_24")
	/// Three SIMD groups add the nodes, bound them and list their open outputs, one vector each, where the first did all (`shareEdits`). Part of that
	/// form and of its check, not for the query with the gate (4 us longer). `DARKBLOOM_QWEN4_SETTLED_SHARE_24=0`: the first alone.
	private static let shareSmall = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_SHARE_24")

	/// At 24 rows the rows pass of the input and of the query leaves 28 cores without work, and the product behind it waits for its codes: `Plan.ahead`.
	/// On a recorded round 1.5 and 2.0 us a launch less (M5 Max); nothing at 104 and 128 rows. The idea of reading the next weights on idle cores is
	/// from submission cc1017ef-33ca-4e1c-8e71-36502bbb7d3a (zereraz). `DARKBLOOM_QWEN4_SETTLED_CODES_AHEAD=0`: the rows alone.
	private static let codesAhead = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_CODES_AHEAD")

	/// Where a branch goes next, and nowhere else: `hyper + branch * injection`, a residual of four streams.
	struct Sink: @unchecked Sendable {
		let hyper: MLXArray, injection: MLXArray
		/// Branch and gates that go into `hyper` first, where the mixer before the branch left its residual out.
		var before: (branch: MLXArray, inject: MLXArray)? = nil
		func fits(_ w: Int) -> Bool {
			hyper.shape == [1, w, 4 * output.n] && injection.shape == [1, w, 4] && hyper.dtype == .bfloat16 && injection.dtype == .bfloat16
		}
	}
	/// Set by a decoder layer while it builds the branch that goes there.
	@TaskLocal static var sink: Sink?

	/// Whether a branch of `w` rows is served with the sink its layer sets.
	static func absorbs(_ w: Int) -> Bool { lock.withLock { states[output.name]?.absorbing[w] != nil } }

	// MARK: What the output gate absorbs

	private static let gateEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GATE_ABSORB")
	/// The gate at 104 and 128 rows from a product and lists of its own (`queryHalves`), the product beside the scores' launch and the lists beside the
	/// weights. From submission e24118ec-e67f-4ea0-ba95-066baee5d6e8 (Meganpark980320). Serves after the same check.
	/// `DARKBLOOM_QWEN4_GATE_LATER=0`: with the query.
	private static let gateLater = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GATE_LATER")
	/// Set by a decoder layer around its attention: the gate half of the query is read through a sigmoid and in no other way.
	@TaskLocal static var gateOnly = false

	// MARK: Launches of one width

	/// Rows, product with its bound, open outputs again. `again` empty: the product's launch does that too.
	struct Plan {
		let shape: Shape, w: Int
		/// For a `Sink` alone: the residual is exact, the branch is not.
		let absorbing: Bool
		/// For a caller under `gateOnly` alone: the query and the gate's sigmoid are exact, the gate is not.
		let gates: Bool
		let rows: Launch, product: Launch
		/// `Shape.lists` as this plan has them.
		let lists: [Int]
		fileprivate let again: [Launch]
		/// The same passes writing into the product's array, where they do. That array is made for one of them and read by nothing before it.
		fileprivate let placed: [Launch?]
		/// The outputs of the second pass, where `product` leaves them out.
		fileprivate var later: Launch? = nil
		/// The input at 24 rows in two launches: q, k, v and the gates, then z. Each writes its outputs where the one launch does.
		fileprivate var cut = [Launch]()
		/// The code of the input's rows pass and of its products, a phase ahead.
		fileprivate var warm: Warm? = nil
		/// `rows` at 24 rows with threadgroups behind those of the rows, for cores that have none: they read what the product's first threadgroups
		/// read from the codes and keep nothing.
		fileprivate var ahead: Launch? = nil
		/// `Form.flat`: `rows` returns no copy of x, and x stands in its place.
		fileprivate var flat = false
		private func packed(_ x: MLXArray) -> [MLXArray] { flat ? [x] + rows([x]) : rows([x]) }
		private func led(_ x: MLXArray, _ tables: [MLXArray]) -> [MLXArray] { ahead.map { $0([x, tables[0]]) } ?? rows([x]) }
		/// The same launches with their large output in an array of `Qwen4ExpKept`.
		fileprivate var owned: Owned? = nil
		var inParts: Bool { again.count == 2 }

		/// In place of the launch that begins z's product, and of z's pass (nil: that one writes into its product's array as it is). The first product has none:
		/// the lists fill its array in place (`placed`), and then it holds the closed q, k and v, whose rows a later round's convolution reads.
		fileprivate struct Owned {
			let z: Launch, closed: Launch?
			/// `Plan.warm` for these: other pipelines, other code.
			let warm: Warm?
		}
		fileprivate var memory: Qwen4ExpKept.Recurrence? { owned == nil ? nil : Qwen4ExpKept.open?.recurrence(rows: w) }

		/// z's pass, into the kept array if there is one.
		private func passZ(_ p: [MLXArray], _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ memory: Qwen4ExpKept.Recurrence?) -> MLXArray? {
			guard placed[1] == nil, let memory, let kept = owned?.closed else { return pass(1, p, x, bank, tables) }
			let paired = shape.paired && lists[1] > 0
			let read: [MLXArray] = p + (paired ? [x, tables[1], bank[0]] : [x, bank[1], bank[2], bank[0]])
			return Qwen4ExpKept.launch(kept, read, into: memory.closed, else: again[1]).first
		}

		/// What the passes read: v and the open outputs, rows out of range, octet sums. `beside`: as in `Qwen4ExpAccelQ8.Plan.together`.
		private func start(
			_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside? = nil, sink: Sink? = nil, keys: Keys? = nil
		) -> (read: [MLXArray], beside: [MLXArray], rows: [MLXArray])? {
			guard absorbing == (sink != nil), sink?.fits(w) ?? true, x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
			var r = packed(x)  // blocks, group sums, row factors, octet sums, rows out of range
			guard r.count == 5 else { return nil }
			let first = keys == nil ? beside?.first(x) ?? [] : []
			if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
			// `Qwen4ExpLaunchOrder.keys` 1: the product of the keys ahead of the query's.
			let keysFirst: [MLXArray]? = Qwen4ExpLaunchOrder.keys == 1 ? keys.flatMap { $0.first(r) } : nil
			let named = keysFirst.map { depends(inputs: Array(r[..<3]), dependencies: $0) } ?? Array(r[..<3])
			var p = product(named + tables + (sink.map { [$0.hyper, $0.injection] } ?? [])), second = [MLXArray]()
			guard p.count == 2 else { return nil }
			if let keys, let keysFirst {
				guard let y = keys.passes(depends(inputs: keysFirst, dependencies: p), r, x) else { return nil }
				(second, p) = (y, depends(inputs: p, dependencies: y))
			} else if let keys {
				guard let y = keys(depends(inputs: r, dependencies: p), x) else { return nil }
				(second, p) = (y, depends(inputs: p, dependencies: y))
			} else if let beside {
				second = first.isEmpty ? [] : beside.second(depends(inputs: first, dependencies: p))
				guard !second.isEmpty else { return nil }
				p = depends(inputs: p, dependencies: second)
			}
			return ([p[0], p[1], r[4], r[3]], second, Array(r[..<3]))
		}
		/// `copy`: into an array of its own in any case.
		fileprivate func pass(_ i: Int, _ p: [MLXArray], _ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], copy: Bool = false) -> MLXArray? {
			let paired = shape.paired && lists[i] > 0, read = p + (paired ? [x, tables[1], bank[0]] : [x, bank[1], bank[2], bank[0]])
			if !copy, let launch = placed[i] {
				// The product's array itself, for readers behind this launch: MLX knows it as an array that the launch writes.
				let made = launch(read)
				return made.count == 1 ? depends(input: p[0], dependencies: made) : nil
			}
			let y = again[i](read)
			return y.count == 1 ? y[0] : nil
		}

		/// The whole projection in one array. `bank`: weight, scales, biases. `tables`: as `makeTables` returns them.
		func callAsFunction(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ sink: Sink? = nil) -> MLXArray? {
			if again.isEmpty { return whole(x, tables, sink: sink)?.y }
			guard again.count == 1, let p = start(x, bank, tables, sink: sink)?.read else { return nil }
			return pass(0, p, x, bank, tables)
		}

		/// The two projections of `embedding`, whose weights lie one after the other in `bank`.
		func pair(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray]) -> [MLXArray]? {
			guard again.count == 1, let p = start(x, bank, tables)?.read else { return nil }
			let y = again[0](p + [x, tables[1], bank[0]])
			return y.count == 2 ? y : nil
		}

		/// The one launch of 24 rows behind its rows pass, with others beside the two.
		func whole(_ x: MLXArray, _ tables: [MLXArray], _ beside: Beside? = nil, sink: Sink? = nil, keys: Keys? = nil) -> (y: MLXArray, beside: [MLXArray])? {
			guard absorbing == (sink != nil), sink?.fits(w) ?? true, again.isEmpty, x.dtype == .bfloat16, x.shape == [1, w, shape.k], tables.count == 3 else { return nil }
			var r = led(x, tables)
			guard r.count == 5 else { return nil }
			let first = keys == nil ? beside?.first(x) ?? [] : []
			if !first.isEmpty { r = depends(inputs: r, dependencies: first) }
			guard let y = product([r[0], r[1], r[2]] + tables + [r[3], r[4]] + (sink.map { [$0.hyper, $0.injection] } ?? [])).first else { return nil }
			if let keys { return keys(depends(inputs: r, dependencies: [y]), x).map { (y, $0) } }
			guard let beside else { return (y, []) }
			guard !first.isEmpty else { return nil }
			let second = beside.second(depends(inputs: first, dependencies: [y]))
			return second.isEmpty ? nil : (y, second)
		}

		/// The input in the two launches of `cut`. `z`: behind the launches that made the given arrays.
		func pieces(_ x: MLXArray, _ tables: [MLXArray]) -> (y: MLXArray, z: Qwen4ExpAccelQ8.Late)? {
			guard cut.count == 2, !absorbing, x.dtype == .bfloat16, x.shape == [1, w, shape.k], tables.count == 3 else { return nil }
			let r = led(x, tables)
			guard r.count == 5, let y = cut[0]([r[0], r[1], r[2]] + tables + [r[3], r[4]]).first else { return nil }
			let last = cut[1]
			return (y, { ready in
				guard !ready.isEmpty else { return nil }
				let late = Array(depends(inputs: ready + r, dependencies: [y])[ready.count...])
				return last([late[0], late[1], late[2]] + tables + [late[3], late[4]]).first?[0..., 0..., 8192 ..< 12_288]
			})
		}

		/// The attention query, its gate, then what `beside` makes, or `keys` in its place.
		func query(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside, _ keys: Keys? = nil) -> [MLXArray]? {
			if again.count == 2 { return halves(x, bank, tables, beside, keys)?.parts }
			guard again.count == 1, let p = start(x, bank, tables, beside, keys: keys), let y = pass(0, p.read, x, bank, tables) else { return nil }
			return [y[0..., 0..., 0 ..< shape.n / 2], y[0..., 0..., (shape.n / 2)...]] + p.beside
		}

		/// The same from `queryHalves`. `steps`: the gate again, its product behind the given launches, the first of which it reads, its pass behind others.
		func halves(
			_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ beside: Beside, _ keys: Keys?
		) -> (parts: [MLXArray], steps: CBv2LateGate.Steps)? {
			guard again.count == 2, let later, let p = start(x, bank, tables, beside, keys: keys), let y = pass(0, p.read, x, bank, tables) else { return nil }
			let read = Array(p.read[2...]), made = p.rows, own = later(depends(inputs: made, dependencies: [y]) + tables + [p.read[1]])
			guard own.count == 2, let gate = pass(1, own + read, x, bank, tables) else { return nil }
			// As in `apart`: `depends` runs on the stream of its first input's maker.
			func behind(_ launches: [MLXArray], _ z: [MLXArray]) -> [MLXArray] { Array(depends(inputs: launches + z, dependencies: [y])[launches.count...]) }
			let steps = CBv2LateGate.Steps(
				product: { launches in launches.first.map { later(behind(launches, made) + tables + [$0]) } ?? [] },
				pass: { product, launches in launches.isEmpty ? nil : pass(1, behind(launches, product) + read, x, bank, tables) })
			return ([y, gate] + p.beside, steps)
		}

		/// The input projection as [q, k, gates], [v], [z]. `front`: the array the first two are slices of. `late`: z again, its pass right behind the launches that made the given arrays.
		/// `both`: the caller may read the z of `parts` and the late one of the same call, so each has a product of its own.
		func apart(_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], both: Bool = false) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late, front: MLXArray)? {
			guard again.count == 2 else { return nil }
			if let later { return apart(x, bank, tables, later, both: both) }
			guard let p = start(x, bank, tables)?.read, let front = pass(0, p, x, bank, tables),
				let z = pass(1, depends(inputs: p, dependencies: [front]), x, bank, tables) else { return nil }
			return (
				[front[0..., 0..., 0 ..< 4160], front[0..., 0..., 4160...], z],
				{ launches in
					// `depends` runs on the stream of its first input's maker, and the product may have been submitted by now.
					guard !launches.isEmpty else { return nil }
					return pass(1, Array(depends(inputs: launches + p, dependencies: [front])[launches.count...]), x, bank, tables)
				}, front
			)
		}

		/// The same with two products. `later` names an output of the first one, so that one barrier stands ahead of both the first pass and `later`.
		private func apart(
			_ x: MLXArray, _ bank: [MLXArray], _ tables: [MLXArray], _ later: Launch, both: Bool
		) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late, front: MLXArray)? {
			guard !absorbing, x.dtype == .bfloat16, x.shape == [1, w, shape.k], bank.count == 3, tables.count == 3 else { return nil }
			let memory: Qwen4ExpKept.Recurrence? = self.memory
			let warm: Warm? = memory == nil ? self.warm : owned?.warm
			let r = packed(warm?.input(x, tables) ?? x)
			guard r.count == 5 else { return nil }
			let made = Array(r[..<3]), read = [r[4], r[3]], p = product(made + tables), mode = Qwen4ExpSettledQ8.zProduct
			guard p.count == 2 else { return nil }
			/// The second product from `named`, which is `made` behind other launches. `marks`: the first one's under another name. `own`: into the kept array,
			/// once a step; the checks' further products have arrays of their own.
			func second(_ named: [MLXArray], _ marks: MLXArray? = nil, own: Qwen4ExpKept.Recurrence? = nil) -> [MLXArray] {
				Qwen4ExpKept.launch(owned?.z, named + tables + [marks ?? p[1]], into: own?.z, else: later)
			}
			var ahead = [MLXArray]()
			if mode == "2" { ahead = second(made, warm?.marks(p[1], tables), own: memory) }
			guard let first = pass(0, (ahead.isEmpty ? p : depends(inputs: p, dependencies: ahead)) + read, x, bank, tables) else { return nil }
			let q = mode == "2" ? ahead : second(depends(inputs: made, dependencies: [first]), own: memory)
			guard q.count == 2 else { return nil }
			let front = mode == "2" || mode == "3" ? first : depends(input: first, dependencies: q)
			// Never into q's array, which is for the closure below: a step evaluates only one of the two. Where a check may read both, this one has
			// a product of its own, for nothing would keep the other's launch from writing while this one reads.
			let source = both && placed[1] != nil ? second(depends(inputs: made, dependencies: [front])) : depends(inputs: q, dependencies: [front])
			guard source.count == 2, let z = pass(1, source + read, x, bank, tables, copy: true) else { return nil }
			var taken = false
			return (
				[front[0..., 0..., 0 ..< 4160], front[0..., 0..., 4160...], z],
				{ launches in
					guard !launches.isEmpty else { return nil }
					func behind(_ y: [MLXArray]) -> [MLXArray] { Array(depends(inputs: launches + y, dependencies: [front])[launches.count...]) }
					// q's array takes the open outputs once. A further call, as in the comparisons at load, has a product of its own.
					guard mode == "3" || (taken && placed[1] != nil) else {
						let into: Qwen4ExpKept.Recurrence? = taken ? nil : memory
						taken = true
						return passZ(behind(q + read), x, bank, tables, into)
					}
					let own = second(behind(made))
					return own.count == 2 ? pass(1, own + read, x, bank, tables) : nil
				}, front
			)
		}
	}

	/// How the launches of a plan are made. Every form gives the same bits; `prepare` checks each on top of those that held.
	struct Form {
		/// The lists from prefix counts.
		var counts = false
		/// The product's sums in registers, with that many SIMD groups a threadgroup.
		var local: Int?
		/// The same for the first product of `split` in its `light` threadgroups.
		var nodes = false
		/// Every pass from lists.
		var last = false
		/// A product for each pass.
		var split = false
		/// Lists of 1,024 outputs for the first pass of a projection of 2,048 columns.
		var long = false
		/// The lists' rows read where they are, not copied to threadgroup memory first.
		var direct = false
		/// What the row factors leave out of the bound: `STEPS` in `rowsSource`.
		var steps = 0
		/// The first product of `split` in other threadgroups.
		var light: LightGroups?
		/// The second one.
		var later: LightGroups?
		/// Or that many of its tiles, all of one word, a threadgroup.
		var laterTiles: Int?
		/// The product in threadgroups of that many tiles beside each other, along the outputs: `ACROSS` in `productSource`.
		var across: Int?
		/// Threadgroups of so many tiles, three or seven, and one SIMD group more for a part of each: `Helped`. A product by itself, without `local`.
		var helped: Int?
		/// The open outputs that a SIMD group takes from a list at a time, a power of two: `BATCH` in `againListSource`.
		var batch = 4
		/// The first or only pass writes into the product's array; the last one of two into that of its own product.
		var place = false, placeLast = false
		/// `Plan.warm`, and products whose long loop is short in such a launch.
		var warm = false
		/// `Plan.ahead`.
		var ahead = false
		/// `nearProduct` for the only or the first product of `split`, and for its second. In the one launch at 24 rows `smallByHand`.
		var near = false, nearLater = false
		/// The loads of an open output in the one launch at 24 rows: `FIXED` in `wholeSource`.
		var fixed = false
		/// The open outputs of that launch from a list: `smallListed`.
		var listed = false
		/// The list of the second of two passes as `wholeListSource`.
		var wholeLater = false
		/// On top of `near` and `nearLater`: a text by its name in `leanTexts`.
		var lean: String? = nil, leanLater: String? = nil
		/// Rows from x itself, for products with operands taken by hand alone: `flatReads`.
		var flat = false
		/// The list of the input's first pass as `gatesFirstList`.
		var gatesFirst = false
	}

	/// Launches of `Qwen4ExpWarmCode` for an input in parts, on the pipelines that serve, and the constant arrays they read in place of x and of
	/// what the launches before make.
	struct Warm: @unchecked Sendable {
		let rows: Launch, first: Launch, later: Launch
		let x: MLXArray, made: [MLXArray], opened: MLXArray
		/// What `later` writes into, for a plan whose product of z does not return its output (`Plan.Owned`): an array nobody else has.
		var written: [MLXArray] = []

		/// x, with the rows pass and the first product warmed beside the launch that makes it.
		func input(_ x: MLXArray, _ tables: [MLXArray]) -> MLXArray {
			let still: [MLXArray] = Qwen4ExpWarmCode.behind(x, [self.x] + made)
			return Qwen4ExpWarmCode.ahead(x, rows([still[0]]) + first(Array(still[1...]) + tables))
		}
		/// The marks of the first product, with the second one warmed beside it.
		func marks(_ opened: MLXArray, _ tables: [MLXArray]) -> MLXArray {
			let still: [MLXArray] = Qwen4ExpWarmCode.behind(opened, made + [self.opened] + written)
			return Qwen4ExpWarmCode.ahead(opened, later(Array(still[..<3]) + tables + Array(still[3...])))
		}
	}

	/// Threadgroups of four tiles, from number `from` on of `tiles`: `LIGHT` in `productSource`. The GPU deals eight neighbouring ones at a time to
	/// the clusters of cores in turn, and the busiest core sets the time.
	struct LightGroups {
		let from: Int, tiles: Int
		static let input = [104: LightGroups(from: 388, tiles: 3), 128: LightGroups(from: 480, tiles: 1)]
		static let z = [128: LightGroups(from: 256, tiles: 4)]  // all alike
		func count(_ all: Int) -> Int { from + (all - 4 * from + tiles - 1) / tiles }
	}

	/// `attentionKeys` of one attention: rows | query, keys | the open outputs of both. At 24 rows without the last step.
	struct Keys {
		let linear: QuantizedLinear  // the query, held, so that its identity stays its own
		let plan: Plan, bank: [MLXArray], tables: [MLXArray]

		func first(_ r: [MLXArray]) -> [MLXArray]? {
			guard r.count == 5, !plan.again.isEmpty else { return nil }
			let p = plan.product(Array(r[..<3]) + tables)
			return p.count == 2 ? p : nil
		}
		func passes(_ p: [MLXArray], _ r: [MLXArray], _ x: MLXArray) -> [MLXArray]? {
			guard let y = plan.pass(0, p + [r[4], r[3]], x, bank, tables) else { return nil }
			return parts(y)
		}
		private func parts(_ y: MLXArray) -> [MLXArray] {
			let k = y[0..., 0..., 0 ..< 512]
			lock.withLock { lastKeys = (k, y) }
			return [k, y[0..., 0..., 512 ..< 1024], y[0..., 0..., 1024...]]
		}

		/// `r`: what `Plan.rows` made of `x`, of the query or of these.
		func callAsFunction(_ r: [MLXArray], _ x: MLXArray) -> [MLXArray]? {
			guard r.count == 5 else { return nil }
			let one = plan.again.isEmpty, p = plan.product(Array(r[..<3]) + tables + (one ? [r[3], r[4]] : []))
			guard p.count == (one ? 1 : 2), let y = one ? p[0] : plan.pass(0, p + [r[4], r[3]], x, bank, tables) else { return nil }
			return parts(y)
		}
	}
	/// The keys made last and the array of all three they are a part of.
	nonisolated(unsafe) private static var lastKeys: (keys: MLXArray, all: MLXArray)?
	/// The array `keys` is the front of, [1, L, 1152], if it was made last.
	static func takeKeys(_ keys: MLXArray) -> MLXArray? {
		lock.withLock {
			let last = lastKeys
			lastKeys = nil
			return last.flatMap { $0.keys === keys ? $0.all : nil }
		}
	}

	/// `againListSource` for z: every place a constant from a pointer or one signed step, the first sums over the lanes and the loop over the columns
	/// written out. The same operations on the same values in the same order. `DARKBLOOM_QWEN4_SETTLED_LIST_Z_WHOLE=0`: as before.
	/// From `261d9e02` (iwantaname21).
	private static let listZWhole = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_Z_WHOLE")
	/// The lists of the input's first pass at 128 rows, spans of 1,024 outputs, in the order 4 5 6 7 0 1 2 3 8: the gates' and v's have more open outputs than
	/// q's and k's, and the heavier threadgroups do not belong at the end. Same lists, each value formed as before. From submission 9fea0fb0.
	/// `DARKBLOOM_QWEN4_SETTLED_LIST_GATES_FIRST=0`: in turn.
	private static let listGatesFirst = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_LIST_GATES_FIRST")
	private static let gatesFirstList: String? = Qwen4ExpWideWindows.edited(againListSource, [
		("const uint m = threadgroup_position_in_grid.x % uint(W), first = threadgroup_position_in_grid.x / uint(W) * uint(SPAN);",
			"const uint m = threadgroup_position_in_grid.x % uint(W), span_ = threadgroup_position_in_grid.x / uint(W), first = (span_ < 8u ? span_ ^ 4u : span_) * uint(SPAN);"),
	])
	private static let wholeListSource: String? = Qwen4ExpWideWindows.edited(againListSource, [
		("// BATCH outputs: 32 lanes, K / 256 fused octets each.", #"""
// Places from here on are signed or pointers: a sum of 32-bit indices can wrap, so the compiler would have to form each one again.
const device uint2* const code0 = (const device uint2*)codes + lane;
const auto x0 = xt + lane;
const auto t0 = st + lane;
#if PAIRS
const device uint4* const pair0 = (const device uint4*)co + uint(N) * uint(K / 256) + (lane >> 3u);
#endif
// BATCH outputs: 32 lanes, K / 256 fused octets each.
"""#),
		("sb[b] = ((const device uint4*)co)[(uint(N) + from[b]) * uint(K / 256) + i0 + (lane >> 3u)];", "sb[b] = pairs[b][i0];"),
		(#"""
  for (uint i0 = 0; i0 < P; i0 += 4u) { \
"""#, #"""
  for (int i0 = 0, at0 = 0; i0 < int(P); i0 += 4, at0 += 128) { \
"""#),
		(#"""
    ALL for (uint i = 0; i < 4u; ++i) { \
      xw[i] = xt[(i0 + i) * 32u + lane]; \
      sm[i] = st[(i0 + i) * 32u + lane]; \
"""#, #"""
    ALL for (int i = 0; i < 4; ++i) { \
      xw[i] = x0[at0 + i * 32]; \
      sm[i] = t0[at0 + i * 32]; \
"""#),
		(#"""
        ww[b][i] = *(const device uint2*)((const device uchar*)codes + from[b] * uint(K) + (i0 + i) * 256u + 8u * lane); \
"""#, #"""
        ww[b][i] = code[b][at0 + i * 32]; \
"""#),
		(#"""
  const uint at = from[b] * uint(K / 64) + 4u * (i0 + i) + (lane >> 3u); \
"""#, #"""
  const uint at = from[b] * uint(K / 64) + 4u * uint(i0 + i) + (lane >> 3u); \
"""#),
		(#"""
  float four[BATCH];

"""#, #"""
  float four[BATCH];
  const device uint2* code[BATCH];
#if PAIRS
  const device uint4* pairs[BATCH];
#endif

"""#),
		(#"""
    four[b] = 0.0f;

"""#, #"""
    four[b] = 0.0f;
    code[b] = code0 + int(from[b]) * int(K / 8);
#if PAIRS
    pairs[b] = pair0 + int(from[b]) * int(K / 256);
#endif

"""#),
		(#"""
  ALL for (uint b = 1; b < uint(BATCH); b *= 2u) {
    ALL for (uint r = 0; r < uint(BATCH / 2) / b; ++r) {
      const bool high = (lane & b) != 0u;
      const float keep = high ? four[2u * r + 1u] : four[2u * r], give = high ? four[2u * r] : four[2u * r + 1u];
      four[r] = keep + simd_shuffle_xor(give, ushort(b));
    }
  }

"""#, #"""
  // Written out: the compiler leaves a loop here whose step doubles.
#define FOLD(b, r) if (r < BATCH / 2 / b) { \
    const bool high = (lane & uint(b)) != 0u; \
    const float even = four[2 * r], odds = four[(2 * r + 1) % BATCH]; \
    four[r] = (high ? odds : even) + simd_shuffle_xor(high ? even : odds, ushort(b)); \
  }
  static_assert(BATCH <= 4, "folds");
  FOLD(1, 0) FOLD(1, 1) FOLD(2, 0)

"""#),
		(#"""
#define FORM(STEP) \
  _Pragma("clang loop unroll(disable)") \
"""#, #"""
#define FORM(STEP) \
  _Pragma("clang loop unroll(full)") \
"""#),
	])

	/// The rows launch of `shape` with `opening` in the place of all it does up to its read of x: a threadgroup of eight SIMD groups a row, which makes that
	/// row of x first (`Qwen4ExpSettledGateUp.rowsOpening`) and returns it in front of the arrays of `rowsPass`.
	static func closingRows(_ shape: Shape, w: Int, steps: Int, opening: String, header: String, inputs: [String], scales: Int) -> Launch? {
		guard w != small, let read = rowsSource.range(of: "+ j * 8u) : uint4(0u);\n") else { return nil }
		let rows = (w + 15) / 16 * 16
		return MLXFast.metalKernel(
			name: "qwen4_settled_rows_closing", inputNames: inputs, outputNames: ["act", "xp", "gx", "lim", "sp", "wild"],
			source: opening + rowsSource[read.upperBound...], header: header, ensureRowContiguous: true
		).prepare(
			template: [("K", shape.k), ("W", w), ("R", 16), ("STEPS", steps), ("JOIN", shape.join), ("S", scales)], grid: (256, rows, 1), threadGroup: (256, 1, 1),
			outputShapes: [[1, w, shape.k], [rows * shape.k], [rows * shape.groups], [rows * shape.factors], [w, shape.k / 8], [rows, shape.k / 256]],
			outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint8])
	}

	/// `absorb`: the outputs that share a list, for a plan that serves a `Sink`. At 24 rows there are no lists. `gates`: as in `Plan`.
	/// `ends`: the product returns both ends of every open output, for a caller that forms again what it needs (`Qwen4ExpSettledDown`).
	static func makePlan(_ shape: Shape, w: Int, form made: Form = Form(), absorb: Int? = nil, gates: Bool = false, ends: Bool = false) -> Plan {
		let (counts, local, last) = (made.counts, made.local, made.last)
		let (k, n, groups) = (shape.k, shape.n, shape.groups), bound = [("JOIN", shape.join)], tiles = local ?? shape.tiles[w] ?? 2
		var lists = absorb.map { [$0] } ?? (last ? shape.lists.map { $0 > 0 ? $0 : 512 } : shape.lists)
		if made.long, absorb == nil, lists[0] > 0 { lists[0] = 1024 }
		if shape.name == query.name { lists = lists.map { _ in lists[0] } }
		let one = w == small, block = one ? w : 16, blocks = (w + block - 1) / block, rows = blocks * block
		let plain = "using namespace metal;\n", columns = "#define COLUMN(o) \(shape.column)\n"
		let template = [("K", k), ("N", n), ("W", w)], how = k == 4096 && w == 104 ? 1 : 2  // `LISTS` in `againListSource`
		let form = absorb != nil ? "_absorb" : (gates ? "_gates" : (ends ? "_ends" : "")), test = absorb != nil ? absorbedSource : (gates ? gateSource : "")
		let tests = "#define ABSORB \(absorb == nil ? 0 : 1)\n#define GATES \(absorb == nil && gates ? 1 : 0)\n#define ENDS \(ends ? 1 : 0)\n"
		// The words of 32 outputs that a product makes: all of them, or those of a pass.
		let split = made.split && !one && shape.passes.count == 2, words = split ? shape.passes : [0 ..< n / 32]
		/// `kept`: y is an array given behind the inputs.
		func product(_ part: Range<Int>, after: Bool = false, few: Bool = false, kept: Bool = false) -> Launch {
			let light = split ? (after ? made.later : made.light) : nil
			let helped: Helped? = split || few || local != nil ? nil : made.helped.flatMap { Helped.forms[$0] }
			let across: Int? = local == nil && light == nil && helped == nil ? made.across : nil
			let plain = after ? made.laterTiles ?? tiles : tiles, size = helped?.tiles ?? across ?? (light == nil ? plain : 4), rows = 32 * blocks, columns = 32 * part.count
			let layout = across != nil ? "#define ACROSS 1\n" : (light == nil ? "" : "#define LIGHT 1\n")
			let inlined = "[[clang::always_inline]] inline "
			// Serving threadgroups of one SIMD group would take themselves for a launch of `few`.
			let short: Bool = split && made.warm && size > 1 && across == nil
			let served: (Int, Int, Int) = light.map { (32 * size * $0.count(blocks * part.count), 1, 1) } ?? (across == nil ? (rows, part.count, 1) : (columns, blocks, 1))
			let threads: Int = 32 * (helped == nil ? size : size + 1)
			let grid: (Int, Int, Int) = helped.map { (threads * $0.count(blocks * part.count), 1, 1) } ?? served
			let absorbed = across != nil || helped?.tiles == 7 ? test.replacingOccurrences(of: "inline bool4", with: inlined + "bool4")
				: split && gates ? test.replacingOccurrences(of: "\ninline ", with: "\n" + inlined) : test
			let large: [[Int]] = kept ? [] : [[1, w, 32 * part.count]], other: [[Int]] = [[w, part.count]] + (ends ? [[w, n]] : [])
			let largeType: [DType] = kept ? [] : [.bfloat16], otherTypes: [DType] = [.uint32] + (ends ? [.bfloat16] : [])
			let place: [String] = kept ? ["y"] : []
			let more: [String] = (after ? ["after"] : []) + (absorb == nil ? [] : ["hyper", "inject"]) + place
			let results: [String] = (kept ? [] : ["y"]) + ["opened"] + (ends ? ["high"] : [])
			let ending: String = (light == nil ? "" : "_light") + (short ? "_short" : "") + (kept ? "_kept" : "")
			let inner: Bool = local != nil || (made.nodes && !after && light != nil)
			let text = productSource(inner, short: short, helped: helped)
			// Sums already in registers, or nodes of their own: the decoding alone.
			let leanName: String? = (after ? made.leanLater : made.lean).map { $0 == "regHalf" && (inner || helped != nil) ? "regHalfRegisters" : $0 }
			let near: String? = ((after ? made.nearLater : made.near) ? nearProduct(text, short: short, helped: helped) : nil).map { n in
				leanName.map { leanTexts[$0].flatMap { Qwen4ExpWideWindows.edited(n, $0) } ?? noText } ?? n
			}
			return MLXFast.metalKernel(
				name: "qwen4_settled_product\(helped.map { "_helped\($0.tiles)" } ?? (across == nil ? "" : "_across"))" + form + (split && gates ? "_half" : "") + (inner ? "_registers" : "") + (after ? "_after" : "") + ending + (near == nil ? "" : "_near" + (leanName.map { "_" + $0 } ?? "")) + (made.flat ? "_flat" : ""),
				inputNames: ["xp", "gx", "lim", "cs", "co", "caps"] + more,
				outputNames: results,
				source: made.flat ? flatReads(near) ?? noText : near ?? text,
				header: matrixHeader + absorbed + tests + layout, ensureRowContiguous: true, mutableInputs: place
			).prepare(
				template: template + bound + [("TILES", size), ("NT0", part.lowerBound), ("NY", 32 * part.count)] + (light.map { [("FROM", $0.from), ("LAST", $0.tiles)] } ?? []),
				grid: few ? fewer(grid, size) : grid, threadGroup: (few ? 32 : threads, 1, 1),
				outputShapes: large + other, outputDTypes: largeType + otherTypes)
		}
		/// The grid of a launch of `few`: single SIMD groups, no further along either side than the serving threadgroups.
		func fewer(_ grid: (Int, Int, Int), _ size: Int) -> (Int, Int, Int) {
			let wide = max(1, grid.0 / (32 * size)), count = Qwen4ExpWarmCode.groups
			return (32 * min(wide, count), max(1, count / wide), 1)
		}
		func whole(_ part: Range<Int>) -> Launch {
			let share = shareSmall && !gates, listed: String? = made.listed ? smallListed(wholeSource, share: share) : nil, text = listed ?? wholeSource
			let near: String? = made.near && w == small ? smallByHand(text) : nil
			return MLXFast.metalKernel(
				name: "qwen4_settled_whole" + form + (even ? "_even" : "") + (made.fixed ? "_fixed" : "") + (listed == nil ? "" : share ? "_listed_share" : "_listed") + (near == nil ? "" : "_near"),
				inputNames: ["xp", "gx", "lim", "cs", "co", "caps", "sp", "wild"] + (absorb == nil ? [] : ["hyper", "inject"]), outputNames: ["y"],
				source: near ?? text, header: matrixHeader + test + columns + tests + "#define EVEN \(even ? 1 : 0)\n#define FIXED \(made.fixed ? 1 : 0)\n", ensureRowContiguous: true
			).prepare(
				template: template + bound + [("NT0", 2 * part.lowerBound)], grid: (128, 2 * part.count, 1), threadGroup: (128, 1, 1),
				outputShapes: [[1, w, n]], outputDTypes: [.bfloat16])
		}
		/// The open outputs among `words`, from lists of `span` where that is not 0. `place`: into the product's array. `kept`: into an array given behind the inputs.
		func list(_ words: Range<Int>, _ span: Int, place: Bool = false, kept: Bool = false) -> Launch {
			let all = split ? words : 0 ..< n / 32      // what its product makes
			let part = template + [("FIRST", words.lowerBound), ("WORDS", words.count), ("NT0", all.lowerBound), ("NY", 32 * all.count)], listed = span > 0, paired = listed && shape.paired
			let two = shape.name == embedding.name, sizes = two ? [embeddingKeys, n - embeddingKeys] : [words.count * 32]
			let arrays = two ? "#define KEYS \(embeddingKeys)\n" : ""
			let whole: String? = listed && made.wholeLater && words.lowerBound > 0 ? wholeListSource : nil
			let turned: String? = listed && made.gatesFirst && words.lowerBound == 0 ? gatesFirstList : nil
			let lines = plain + columns + "#define TURNS \(turns ? 1 : 0)\n#define BATCH \(made.batch)\n" + (listed && counts ? "#define LISTS \(how)\n" : "") + (paired ? "#define PAIRS 1\n" : "") + (listed && made.direct ? "#define DIRECT 1\n" : "") + (place ? "#define PLACE 1\n" : "")
			let given: [String] = kept ? ["codes", "y"] : ["codes"], mark: Bool = place || kept
			let results: [String] = mark ? ["made"] : (two ? ["keys", "values"] : ["y"])
			let written: [String] = place ? ["y1"] : (kept ? ["y"] : [])
			let shapes: [[Int]] = mark ? [[1]] : sizes.map { [1, w, $0] }
			return MLXFast.metalKernel(
				name: "qwen4_settled_again\(made.batch == 4 ? "" : "_by\(made.batch)")" + (listed ? "_list" : "") + shape.label + (listed && counts ? "_counts\(how)" : "") + (paired ? "_pairs" : "") + (listed && made.direct ? "_direct" : "") + (whole == nil ? "" : "_whole") + (turned == nil ? "" : "_turned") + (place ? "_place" : kept ? "_kept" : ""),
				inputNames: ["y1", "open", "wild", "sp", "x"] + (paired ? ["co"] : ["sc", "bi"]) + given, outputNames: results,
				source: whole ?? turned ?? (listed ? againListSource : againSource), header: arrays + lines, ensureRowContiguous: true, mutableInputs: written
			).prepare(
				template: listed ? part + [("SPAN", span)] : part,
				grid: listed ? (128 * w * ((words.count * 32 + span - 1) / span), 1, 1) : (16 * words.count, w, 1),
				threadGroup: listed ? (128, 1, 1) : (32, shape.together, 1), outputShapes: shapes,
				outputDTypes: mark ? [.uint32] : Array(repeating: .bfloat16, count: sizes.count))
		}
		/// `ahead`: with so many threadgroups more, which read the first bytes of the codes.
		func rowsPass(_ count: Int, ahead: Int = 0) -> Launch {
			let sums: [[Int]] = [[rows * groups], [rows * shape.factors], [w, k / 8], [rows, k / 256]]
			let types: [DType] = [.float32, .bfloat16, .float32, .uint8]
			if made.flat {
				return MLXFast.metalKernel(
					name: "qwen4_settled_rows_flat", inputNames: ["x"], outputNames: ["gx", "lim", "sp", "wild"], source: flatRowsSource ?? noText,
					header: plain, ensureRowContiguous: true
				).prepare(
					template: [("K", k), ("W", w), ("R", block), ("STEPS", made.steps)] + bound, grid: (k / 8, count, 1), threadGroup: (256, 1, 1),
					outputShapes: sums, outputDTypes: types)
			}
			return MLXFast.metalKernel(
				name: ahead == 0 ? "qwen4_settled_rows" : "qwen4_settled_rows_ahead", inputNames: ["x"] + (ahead == 0 ? [] : ["codes"]),
				outputNames: ["xp", "gx", "lim", "sp", "wild"], source: (ahead == 0 ? "" : aheadSource) + rowsSource,
				header: plain, ensureRowContiguous: true
			).prepare(
				template: [("K", k), ("W", w), ("R", block), ("STEPS", made.steps)] + bound + (ahead == 0 ? [] : [("ROWS", count), ("MORE", ahead)]),
				grid: (k / 8, count + ahead * 256 / (k / 8), 1), threadGroup: (256, 1, 1),
				outputShapes: [[rows * k]] + sums, outputDTypes: [.bfloat16] + types)
		}
		var warm: Warm?
		if made.warm, split {
			let marks: MLXArray = MLXArray.zeros([w, words[0].count], dtype: .uint32), x: MLXArray = MLXArray.zeros([1, w, k], dtype: .bfloat16)
			let read: [MLXArray] = [
				made.flat ? x : MLXArray.zeros([rows * k], dtype: .bfloat16), MLXArray.zeros([rows * groups], dtype: .float32), MLXArray.zeros([rows * shape.factors], dtype: .bfloat16),
			]
			eval([marks, x] + read)
			warm = Warm(
				rows: rowsPass(Qwen4ExpWarmCode.groups), first: product(words[0], few: true), later: product(shape.passes[1], after: true, few: true),
				x: x, made: read, opened: marks)
		}
		var owned: Plan.Owned?
		if split, shape.name == input.name, absorb == nil, !gates, !ends, Qwen4ExpKept.wants(.recurrence, rows: w) {
			let words: Range<Int> = shape.passes[1]
			func z(few: Bool) -> Launch { product(words, after: true, few: few, kept: true) }
			let ahead: Warm? = warm.map { plain -> Warm in
				// The launch ahead writes into an array that nobody else has.
				let own: MLXArray = MLXArray.zeros([1, w, 32 * words.count], dtype: .bfloat16)
				eval(own)
				return Warm(rows: plain.rows, first: plain.first, later: z(few: true), x: plain.x, made: plain.made, opened: plain.opened, written: [own])
			}
			let inPlace: Bool = made.placeLast && counts && lists[1] > 0  // as `placed` below
			owned = Plan.Owned(z: z(few: false), closed: inPlace ? nil : list(words, lists[1], kept: true), warm: ahead)
		}
		var plan = Plan(
			shape: shape, w: w, absorbing: absorb != nil, gates: gates,
			rows: rowsPass(rows),
			product: one ? whole(0 ..< n / 32) : product(words[0]),
			lists: lists,
			again: one ? [] : zip(shape.passes, lists).map { list($0, $1) },
			placed: one ? [] : zip(shape.passes, lists).enumerated().map { i, pass in
				// Only where the pass has a product to itself and its list comes from prefix counts.
				let wanted = i == 0 ? made.place : made.placeLast
				return wanted && counts && !ends && pass.1 > 0 && (split || shape.passes.count == 1) && shape.name != embedding.name ? list(pass.0, pass.1, place: true) : nil
			}, later: split ? product(shape.passes[1], after: true) : nil,
			cut: one && shape.name == input.name && absorb == nil ? shape.passes.map { whole($0) } : [], warm: warm,
			ahead: made.ahead && one && k == 2048 ? rowsPass(rows, ahead: 28) : nil, owned: owned)
		plan.flat = made.flat
		return plan
	}

	// MARK: Tables, once a layer

	static func makeTables(_ shape: Shape) -> Launch {
		let (k, n, groups) = (shape.k, shape.n, shape.groups)
		return MLXFast.metalKernel(
			name: "qwen4_settled_tables" + shape.label + (shape.paired ? "_pairs" : ""), inputNames: ["w", "sc", "bi"], outputNames: ["cs", "co", "caps"],
			source: tableSource, header: "using namespace metal;\n#define COLUMN(o) \(shape.column)\n" + (shape.paired ? "#define PAIRS 1\n" : ""), ensureRowContiguous: true
		).prepare(
			template: [("K", k), ("N", n), ("JOIN", shape.join)], grid: (groups, n, 1), threadGroup: (groups, 4, 1),
			outputShapes: [[n * k], [shape.coefficients], [n * shape.factors]], outputDTypes: [.int8, .bfloat16, .bfloat16])
	}

	// MARK: Serving

	private struct Layer {
		let linear: QuantizedLinear  // held, so that its identity stays its own
		let key: Bank.Key
		let bank: [MLXArray], tables: [MLXArray]
		let summed: Bool  // its caller has the octet sums and hands them to the present kernel: only the recurrence does
		/// By width, for a query: the launches beside it.
		let beside: [Int: Beside]
		/// For `embedding`: the values. `linear` has the keys, `bank` both.
		var values: QuantizedLinear? = nil
	}
	private struct State {
		var layers = [ObjectIdentifier: Layer]()
		var plans = [Int: Plan]()  // by width; absent: the present kernel serves
		var absorbing = [Int: Plan]()  // by width, for a branch with a sink; absent: every branch exact
		var gates = [Int: Plan]()  // by width, for a query under `gateOnly`; absent: every gate exact
		var stream: StreamOrDevice?
	}
	private static let lock = NSLock()
	nonisolated(unsafe) private static var states = [String: State]()  // by shape

	nonisolated(unsafe) private static var keySets = [Int: [ObjectIdentifier: Keys]]()  // by width and query

	static func reset() { lock.withLock { states.removeAll(); keySets.removeAll() } }
	/// The codes that this projection's settled product reads at that width; nil where none serves.
	static func codes(_ linear: Linear, rows w: Int) -> MLXArray? {
		lock.withLock {
			for state in states.values where (state.plans[w] ?? state.absorbing[w] ?? state.gates[w]) != nil {
				if let layer = state.layers[ObjectIdentifier(linear)] { return layer.tables.first }
			}
			return nil
		}
	}
	private static func keySet(_ q: QuantizedLinear, _ w: Int) -> Keys? { lock.withLock { keySets[w]?[ObjectIdentifier(q)] } }

	private static func find(
		_ shape: Shape, _ q: QuantizedLinear, _ biases: MLXArray, _ w: Int, absorbing: Bool = false, gates: Bool = false
	) -> (Layer, Plan)? {
		guard let (layer, plan) = lock.withLock({ () -> (Layer, Plan)? in
			guard let state = states[shape.name], let plan = (absorbing ? state.absorbing : gates ? state.gates : state.plans)[w],
				let layer = state.layers[ObjectIdentifier(q)],
				state.stream == .default else { return nil }
			return (layer, plan)
		}) else { return nil }
		// As in `Qwen4ExpAccelQ8.find`: inside a compiled trace the parameters have no identity and the layer alone is trusted.
		if let id = Bank.key(q.weight, q.scales, biases), id != layer.key { return nil }
		return (layer, plan)
	}

	/// The plan for a query: with exact gates only where the caller needs them or the other one did not hold.
	private static func findQuery(_ q: QuantizedLinear, _ biases: MLXArray, _ w: Int) -> (Layer, Plan)? {
		if gateOnly, let found = find(query, q, biases, w, gates: true) { return found }
		return find(query, q, biases, w)
	}

	/// An output projection, or the input or the query at 24 rows. nil: the caller's present kernel serves.
	static func serve(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int) -> MLXArray? {
		guard let shape = [output, input, query].first(where: { $0.k == k && $0.n == n }),
			shape.name != query.name || x.dim(1) == small else { return nil }
		if shape.name == output.name, let sink, let (layer, plan) = find(shape, q, biases, x.dim(1), absorbing: true),
			let y = plan(x, [q.weight, q.scales, biases], layer.tables, sink)
		{
			Qwen4ExpServedLog.note(.q8, "settled, absorbed", (k, n, x.dim(1)))
			return y
		}
		let found = shape.name == query.name ? findQuery(q, biases, x.dim(1)) : find(shape, q, biases, x.dim(1))
		guard let (layer, plan) = found, !plan.inParts, let y = plan(x, [q.weight, q.scales, biases], layer.tables) else { return nil }
		Qwen4ExpServedLog.note(.q8, plan.gates ? "settled, gates absorbed" : "settled", (k, n, x.dim(1)))
		return y
	}

	/// Whether the settled query has settled keys beside it at that width.
	static func hasKeys(_ q: Linear, _ w: Int) -> Bool {
		guard let q = q as? QuantizedLinear, let biases = q.biases else { return false }
		return keySet(q, w) != nil && find(query, q, biases, w) != nil
	}

	/// The query at 24 rows with the launches for the keys beside it, or nil: `Qwen4ExpAccelQ8.serve` goes on.
	static func smallQuery(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, beside: Beside) -> (MLXArray, [MLXArray])? {
		guard smallQueryBeside, x.dim(1) == small, let (layer, plan) = findQuery(q, biases, small),
			let y = plan.whole(x, layer.tables, beside, keys: keySet(q, small)) else { return nil }
		Qwen4ExpServedLog.note(.q8, plan.gates ? "settled, keys beside, gates absorbed" : "settled, keys beside", (query.k, query.n, small))
		return y
	}

	/// The GDN input projection in the parts of `Qwen4ExpAccelQ8.apart`, or nil: that one serves.
	static func apart(
		_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, k: Int, n: Int, checking: Bool
	) -> (parts: [MLXArray], late: Qwen4ExpAccelQ8.Late, front: MLXArray)? {
		guard k == input.k, n == input.n, let (layer, plan) = find(input, q, biases, x.dim(1)),
			let y = plan.apart(x, [q.weight, q.scales, biases], layer.tables, both: checking) else { return nil }
		Qwen4ExpServedLog.note(.q8, "settled, z apart", (k, n, x.dim(1)))
		return y
	}

	/// The input at 24 rows as [1, 24, 12352] without z, and z by itself, or nil.
	static func smallApart(_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray) -> (y: MLXArray, z: Qwen4ExpAccelQ8.Late)? {
		guard x.ndim == 3, x.dim(1) == small, let (layer, plan) = find(input, q, biases, small), let y = plan.pieces(x, layer.tables) else { return nil }
		Qwen4ExpServedLog.note(.q8, "settled, z in a launch of its own", (input.k, input.n, small))
		return y
	}

	/// The attention query and its gate, with the launches beside them, or nil: `Qwen4ExpAccelQ8.queryApart` serves its own.
	static func queryApart(
		_ q: QuantizedLinear, _ biases: MLXArray, _ x: MLXArray, beside: Beside
	) -> (parts: [MLXArray], beside: [MLXArray], steps: CBv2LateGate.Steps?)? {
		guard let (layer, plan) = findQuery(q, biases, x.dim(1)) else { return nil }
		if plan.inParts {
			guard let y = plan.halves(x, [q.weight, q.scales, biases], layer.tables, beside, keySet(q, x.dim(1))) else { return nil }
			Qwen4ExpServedLog.note(.q8, "settled, query, the gate behind it", (query.k, query.n, x.dim(1)))
			return (Array(y.parts[..<2]), Array(y.parts[2...]), y.steps)
		}
		guard let y = plan.query(x, [q.weight, q.scales, biases], layer.tables, beside, keySet(q, x.dim(1))) else { return nil }
		Qwen4ExpServedLog.note(.q8, plan.gates ? "settled, query and gate, gates absorbed" : "settled, query and gate", (query.k, query.n, x.dim(1)))
		return (Array(y[..<2]), Array(y[2...]), nil)
	}

	/// Keys and values of the per-layer embedding, or nil: `Qwen4ExpVerifyFold8.projectPair` goes on. In a round's window alone, whose kernels
	/// this was compared with: a prompt of as many rows has another one.
	static func pair(_ x: MLXArray, _ keys: Linear, _ values: Linear) -> (MLXArray, MLXArray)? {
		guard embedding.enabled, x.ndim == 3, Qwen4ExpWideWindow.rows == x.dim(1), let q = keys as? QuantizedLinear, let biases = q.biases,
			let (layer, plan) = find(embedding, q, biases, x.dim(1)), layer.values === values, let y = plan.pair(x, layer.bank, layer.tables) else { return nil }
		Qwen4ExpServedLog.note(.q8, "settled, embedding", (embedding.k, embedding.n, x.dim(1)))
		return (y[0], y[1])
	}

	/// For `Qwen4ExpFirstUse`: every launch that serves, once on every layer, so that a request is not the first to read a layer's tables
	/// since the load checks. One layer at a time, so that the next one takes its buffers. Returns the last layer's results.
	static func firstUse() -> [MLXArray] {
		lock.withLock { states }.values.flatMap { now -> [MLXArray] in
			var plans: [Plan] = Array(now.plans.values)
			plans.append(contentsOf: now.absorbing.values)
			plans.append(contentsOf: now.gates.values)
			return plans.flatMap { plan -> [MLXArray] in
				let x = MLXRandom.normal([1, plan.w, plan.shape.k], key: MLXRandom.key(UInt64(0x5351_4000 + plan.w))).asType(.bfloat16)
				var last = [MLXArray]()
				for layer in now.layers.values {
					last = outputs(plan, x, layer)
					if plan.w == small, plan.shape.n == query.n, let keys = keySet(layer.linear, small) { last += keys(plan.rows([x]), x) ?? [] }
					eval(last)
				}
				return last
			}
		}
	}

	/// The projection as it serves, in one array or in its parts, and what runs beside it; empty: a launch failed.
	private static func outputs(_ plan: Plan, _ x: MLXArray, _ layer: Layer) -> [MLXArray] {
		if plan.absorbing {
			func zeros(_ size: Int) -> MLXArray { MLXArray.zeros([1, plan.w, size], dtype: .bfloat16) }
			return plan(x, layer.bank, layer.tables, Sink(hyper: zeros(4 * output.n), injection: zeros(4))).map { [$0] } ?? []
		}
		if layer.values != nil { return plan.pair(x, layer.bank, layer.tables) ?? [] }
		if let beside = layer.beside[plan.w] { return plan.query(x, layer.bank, layer.tables, beside, keySet(layer.linear, plan.w)) ?? [] }
		guard plan.inParts else { return plan(x, layer.bank, layer.tables).map { [$0] } ?? [] }
		guard let y = plan.apart(x, layer.bank, layer.tables) else { return [] }
		// z as the wide step takes it, where that is another launch.
		return plan.placed[1] == nil ? y.parts : y.late([y.parts[1]]).map { Array(y.parts[..<2]) + [$0] } ?? []
	}

	// MARK: Checks and choice, at load

	/// The output projections, after `prepareWideQ8` and `prepareParts`, which chooses between the other output kernels: every layer
	/// against what `applyWideQ8` serves now, then the time, with the passes behind the product. All layers or none.
	static func prepare(_ all: [Qwen4ExpDecoderLayer]) {
		let linears = all.compactMap { layer -> (Linear, summed: Bool)? in
			if let recurrence = layer.linearAttn { return (recurrence.outProj, true) }
			return attention ? layer.selfAttn.map { ($0.oProj, false) } : nil
		}
		prepare(output, linears.map(\.0), summed: linears.map(\.summed))
		if embedding.enabled, let ple = all.compactMap(\.ple).first { prepareEmbedding(ple.keyProj, ple.valueProj) }
		guard smallQueryEnabled else { return }
		prepare(query, all.compactMap { $0.selfAttn?.qProj }, only: small)
		Qwen4ExpWideWindow.prepareSmallSplit(all.compactMap(\.selfAttn))
	}

	/// The same for the fused input projections against the parts of `Qwen4ExpAccelQ8.apart`. `prepareParts` calls it before it compares
	/// the parts that serve through the whole step.
	static func prepareInputs(_ linears: [Linear]) { prepare(input, linears) }

	/// The same for the attention queries, each with the launches beside it by width, against `Qwen4ExpAccelQ8.queryApart`.
	static func prepareQueries(_ all: [(linear: Linear, beside: [Int: Beside])]) { prepare(query, all.map(\.linear), besides: all.map(\.beside)) }

	/// One tile a threadgroup, its operands taken by hand and its sums in registers: from `261d9e02` (iwantaname21). `DARKBLOOM_QWEN4_SETTLED_NEAR_KEYS=0`: as before.
	private static let nearKeys = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_SETTLED_NEAR_KEYS")

	/// The keys' plan in that text, if its values and marks are those of `plan` on all layers and kinds of `probes`. At 24 rows, in one launch: `smallByHand`.
	private static func fixedKeys(_ plan: Plan, _ tables: [[MLXArray]], _ inputs: [MLXArray], lean: String? = nil) -> Plan? {
		let one = plan.w == small
		guard lean == nil || !one else { return nil }
		let listed = one && listSmall && fixedSmall && smallListed(wholeSource) != nil
		guard one ? listed || nearSmall && smallFits : nearKeys && supportsRegisterReads(plan.shape) else { return nil }
		return try? withError { fault -> Plan? in
			let hand = !one || nearSmall && smallFits
			var form = Form(counts: prefixCounts && turns, local: one ? nil : 1, steps: roundingSteps(), near: hand, fixed: listed, listed: listed)
			form.lean = lean
			let next = makePlan(plan.shape, w: plan.w, form: form)
			let packed = inputs.map { Array(plan.rows([$0]).prefix(one ? 5 : 3)) }
			guard packed.allSatisfy({ $0.count == (one ? 5 : 3) }) else { return nil }
			try checkedEval(packed.flatMap { $0 })
			for table in tables {
				var equal = [MLXArray]()
				for rows in packed {
					let given: [MLXArray] = Array(rows[..<3]) + table + Array(rows[3...])
					let old = plan.product(given), new = next.product(given)
					guard old.count == (one ? 1 : 2), new.count == old.count else { return nil }
					equal.append((old[0].view(dtype: .uint16) .== new[0].view(dtype: .uint16)).all())
					if !one { equal.append((old[1] .== new[1]).all()) }
				}
				try checkedEval(equal)
				try fault.check()
				guard equal.allSatisfy({ $0.item(Bool.self) }) else { return nil }
			}
			return next
		}
	}

	/// `attentionKeys` against the key fragments, which `beside` gives for an attention and a width, on every layer and every kind of `probes`.
	/// `only`: that width beside those that serve already, on their tables.
	static func prepareKeys(_ all: [Qwen4ExpAttention], only: Int? = nil, _ beside: (Qwen4ExpAttention, Int) -> Beside?) {
		let shape = attentionKeys, make = makeTables(shape), cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
		func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.k)x\(shape.n) \(text)\n".utf8)) }
		guard shape.enabled, !all.isEmpty, Device.defaultDevice().deviceType == .gpu, Qwen4ExpAccelQ8.nearest32 else { return }
		guard Memory.activeMemory + 2 * (all.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return say("no room") }
		var layers = [(attention: Qwen4ExpAttention, query: QuantizedLinear, bank: [MLXArray], tables: [MLXArray])]()
		let held = lock.withLock { only == nil ? nil : keySets.values.first }
		for a in all {
			guard let q = a.qProj as? QuantizedLinear else { return say("a layer has another shape or range") }
			if let own = held?[ObjectIdentifier(q)] {
				layers.append((a, q, own.bank, own.tables))
				continue
			}
			let linears: [(Linear?, Int)] = [(a.kProj, 512), (a.vProj, 512), (a.indexer.denseKeyOnlyLinear(), 128)]
			let banks = linears.compactMap { linear, n in (linear as? QuantizedLinear).flatMap { checked(shape, $0, n: n) } }
			guard banks.count == 3 else { return say("a layer has another shape or range") }
			let bank = (0 ..< 3).map { i in contiguous(concatenated(banks.map { $0[i] }, axis: 0)) }, tables = make(bank)
			guard tables.count == 3, (try? checkedEval(bank + tables)) != nil else { return say("no tables") }
			layers.append((a, q, bank, tables))
		}
		for w in only.map({ [$0] }) ?? ([small] + widths) where CBv2CopiedWide.widths.contains(w) && beside(all[0], w) != nil {
			let ordinary = makePlan(shape, w: w, form: Form(counts: prefixCounts && turns, steps: roundingSteps())), kinds = probes(w: w, shape)
			let read = fixedKeys(ordinary, layers.map(\.tables), kinds.map(\.x))
			let leanKeys = read != nil && (w == 104 ? leanKeys104 : w == 128 && leanKeys128)
			let fewer = leanKeys ? fixedKeys(ordinary, layers.map(\.tables), kinds.map(\.x), lean: "regHalfRegisters") : nil
			if leanKeys { say("W=\(w), the keys' operands lean: " + (fewer != nil ? "bit-exact on \(layers.count) layers, serves" : "not used")) }
			let fixed = fewer ?? read, plan = fixed ?? ordinary
			var made = [ObjectIdentifier: Keys]()
			// What differs, "" if nothing; nil: a launch failed.
			let differs: String? = try? withError { fault -> String in
				try checkedEval(kinds.map(\.x))
				for (i, layer) in layers.enumerated() {
					guard let now = beside(layer.attention, w) else { return "no key fragments" }
					let keys = Keys(linear: layer.query, plan: plan, bank: layer.bank, tables: layer.tables)
					var equal = [MLXArray]()
					for kind in kinds {
						let old = now.second(now.first(kind.x)), new = keys(plan.rows([kind.x]), kind.x) ?? []
						guard old.count == 3, new.count == 3 else { return "no output" }
						equal += zip(old, new).map(alike)
					}
					try checkedEval(equal)
					try fault.check()
					if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "layer \(i) differs on \(kinds[j / 3].name)" }
					made[ObjectIdentifier(layer.query)] = keys
				}
				// The query in the launches it is served in: it was compared beside the key fragments, and these take their place. Each call has a
				// product of its own.
				guard w != small, let state = lock.withLock({ states[query.name] }) else { return "" }
				for served in [state.plans[w], state.gates[w]].compactMap({ $0 }) {
					for (i, layer) in layers.enumerated() {
						guard let own = state.layers[ObjectIdentifier(layer.query)], let keys = made[ObjectIdentifier(layer.query)] else { continue }
						guard let now = beside(layer.attention, w) else { return "no key fragments" }
						var equal = [MLXArray]()
						for kind in kinds {
							guard let old = served.query(kind.x, own.bank, own.tables, now), let new = served.query(kind.x, own.bank, own.tables, now, keys),
								old.count == 5, new.count == 5 else { return "no query" }
							equal += zip(old, new).map(alike)
						}
						try checkedEval(equal)
						try fault.check()
						if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "layer \(i): the query beside them differs on \(kinds[j / 5].name)" }
					}
				}
				return ""
			}
			if differs == "" { lock.withLock { keySets[w] = made } }
			say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers, serves" + (fixed == nil ? "" : ", operands taken by hand") : differs ?? "a launch failed"))
		}
	}

	/// `embedding` against the two projections that serve now, by width, on every kind of `probes`.
	private static func prepareEmbedding(_ keys: Linear, _ values: Linear) {
		let shape = embedding, cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory)), counts = prefixCounts && turns
		func say(_ text: String) { FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.k)x\(shape.n) \(text)\n".utf8)) }
		guard Device.defaultDevice().deviceType == .gpu, Qwen4ExpAccelQ8.nearest32 else { return }
		guard Memory.activeMemory + 6 * shape.tableBytes <= cap / 10 * 8 else { return say("no room") }
		guard let q = keys as? QuantizedLinear, let v = values as? QuantizedLinear, let first = checked(shape, q, n: embeddingKeys),
			let second = checked(shape, v, n: shape.n - embeddingKeys), let key = Bank.key(first[0], first[1], first[2])
		else { return say("a projection has another shape or range") }
		let bank = zip(first, second).map { contiguous(concatenated([$0, $1], axis: 0)) }, tables = makeTables(shape)(bank)
		guard tables.count == 3, (try? checkedEval(bank + tables)) != nil else { return say("no tables") }
		let layer = Layer(linear: q, key: key, bank: bank, tables: tables, summed: false, beside: [:], values: v)
		var plans = [Int: Plan]()
		for w in widths where CBv2CopiedWide.widths.contains(w) {
			let form = Form(counts: counts, long: counts && longLists, direct: counts && listDirect, steps: roundingSteps()), plan = makePlan(shape, w: w, form: form)
			// What differs, "" if nothing; nil: a launch failed.
			let differs: String? = try? withError { fault -> String in
				let found = try difference(plan, [layer])
				try fault.check()
				return found ?? ""
			}
			if differs == "" { plans[w] = plan }
			say("W=\(w): " + (differs == "" ? "keys and values bit-exact, serves" : differs ?? "a launch failed"))
		}
		if !plans.isEmpty { lock.withLock { states[shape.name] = State(layers: [ObjectIdentifier(q): layer], plans: plans, stream: .default) } }
	}

	/// The input projection at one width back to `Qwen4ExpAccelQ8.apart`. True if that changed anything.
	static func dropInput(_ w: Int) -> Bool {
		lock.withLock {
			guard states[input.name]?.plans.removeValue(forKey: w) != nil else { return false }
			if states[input.name]?.plans.isEmpty == true { states[input.name] = nil }
			return true
		}
	}

	/// `only`: that width beside those that serve already, on their tables where there are any.
	private static func prepare(_ shape: Shape, _ linears: [Linear], summed: [Bool]? = nil, besides: [[Int: Beside]] = [], only: Int? = nil) {
		let before = lock.withLock { () -> State? in
			if only == nil { states[shape.name] = nil }
			return states[shape.name]
		}
		let widths = (only.map { [$0] } ?? (shape.n == input.n && smallEnabled ? [small] : []) + widths).filter { w in
			CBv2CopiedWide.widths.contains(w) && besides.allSatisfy { $0[w] != nil }
		}
		guard shape.enabled, !widths.isEmpty, Device.defaultDevice().deviceType == .gpu else { return }
		func say(_ text: String) {
			FileHandle.standardError.write(Data("[qwen4-settled-q8] \(shape.k)x\(shape.n) \(text)\n".utf8))
		}
		guard Qwen4ExpAccelQ8.nearest32 else { return say("the matrix units do not round to nearest") }
		let banks = linears.compactMap { linear in (linear as? QuantizedLinear).flatMap { q in checked(shape, q).map { (q, $0) } } }
		guard !banks.isEmpty, banks.count == linears.count else { return say("a layer has another shape or range") }
		let cap = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory))
		let held = before.map { state in banks.compactMap { state.layers[ObjectIdentifier($0.0)] } } ?? []
		guard before == nil || held.count == banks.count else { return say("other layers serve") }
		guard before != nil || Memory.activeMemory + (banks.count + 4) * shape.tableBytes <= cap / 10 * 8 else { return say("no room") }

		let made: [Layer]? = before != nil ? held : (try? withError { fault -> [Layer] in
			let launch = makeTables(shape)
			var layers = [Layer]()
			for (i, (q, bank)) in banks.enumerated() {
				let tables = launch(bank)
				guard tables.count == 3, let key = Bank.key(bank[0], bank[1], bank[2]) else { return [] }
				try checkedEval(tables)
				layers.append(Layer(
					linear: q, key: key, bank: bank, tables: tables, summed: summed?[i] ?? false, beside: besides.isEmpty ? [:] : besides[i]))
			}
			try fault.check()
			return layers
		})
		guard let layers = made, layers.count == banks.count else { return say("no tables") }

		var plans = [Int: Plan](), absorbing = [Int: Plan](), gates = [Int: Plan]()
		func attempt<T>(_ body: () throws -> T) -> T? {
			try? withError { fault -> T in
				let value = try body()
				try fault.check()
				return value
			}
		}
		for w in widths {
			let plan = makePlan(shape, w: w)
			// What differs, "" if nothing; nil: a launch failed.
			let differs = attempt { try difference(plan, layers) ?? "" }
			let faster = differs == "" ? attempt { try race(plan, layers) } : nil
			if faster == true { plans[w] = plan }
			// Each form of a launch by itself, on top of those that held.
			let listed = turns && shape.lists.contains { $0 > 0 && $0 <= 1024 }
			let groups: Int? = w == 104 && shape.n == output.n && registers != "query" ? 1 : (w == 128 && shape.n == query.n && registers != "out" ? 4 : nil)
			var form = Form()
			let no: Set<String> = ["0", "false", "off", "no"], inRegisters = !no.contains(registers) && groups != nil
			let apart = !no.contains(zProduct) && shape.passes.count == 2
			let forms: [(name: String, wanted: Bool, change: (inout Form) -> Void)] = [
				("lists from prefix counts", prefixCounts && listed, { $0.counts = true }),
				("sums in registers", inRegisters, { $0.local = groups }),
				("every pass from lists", listLast && listed && shape.lists.contains(0), { $0.last = true }),
				("a product for each pass", apart, { $0.split = true }),
				("lists of 1,024", longLists && listed && prefixCounts && shape.k == 2048, { $0.long = true }),
				("rows read in place", listDirect && listed && prefixCounts && (shape.k == 2048 || w == 104), { $0.direct = true }),
				("a bound of the steps that round", roundingSteps() != 0, { $0.steps = roundingSteps() }),
				("the codes read ahead", codesAhead && w == small && (shape.name == input.name || shape.name == query.name), { $0.ahead = true }),
				("lighter groups last", lightGroups && apart && shape.name == input.name && LightGroups.input[w] != nil, { $0.light = LightGroups.input[w] }),
				("the first product's sums in registers", nodesFirst && apart && w == 128 && shape.name == input.name && LightGroups.input[w] != nil, { $0.nodes = true }),
				("z in groups of four and three", zFours && w == 104 && apart && shape.name == input.name, { $0.laterTiles = 4 }),
				("z in groups of four", zFours && zFours128 && apart && shape.name == input.name && LightGroups.z[w] != nil, { $0.later = LightGroups.z[w] }),
				("open outputs into the product's array", listed && (shape.name == input.name ? placeIn : shape.name == query.name ? placeQuery : placeOut), { $0.place = true }),
				("z's open outputs into its product's array", listed && placeZ && Qwen4ExpAccelQ8.lateEnabled && shape.name == input.name, { $0.placeLast = true }),
				("z's list with its loop written out", listZWhole && listed && shape.name == input.name && wholeListSource != nil, { $0.wholeLater = true }),
				("the first list's heavier spans first", listGatesFirst && listed && w == 128 && shape.name == input.name && gatesFirstList != nil, { $0.gatesFirst = $0.counts && $0.long }),
				("code a phase ahead", Qwen4ExpWarmCode.enabled && apart && zProduct == "2" && shape.name == input.name, { $0.warm = true }),
				("the first product's operands taken by hand", nearIn && apart && w != small && shape.name == input.name, { $0.near = true }),
				("z's operands taken by hand", (w == 128 ? nearZ : w == 104 && nearZ104) && apart && shape.name == input.name, { $0.nearLater = true }),
				("the first product's operands lean", (w == 104 ? leanIn104 : w == 128 && leanIn128) && apart && shape.name == input.name, { $0.lean = "regHalf" }),
				("z's operands lean", (w == 104 ? leanZ104 : w == 128 && leanZ128) && apart && shape.name == input.name, { $0.leanLater = "regHalf" }),
				("rows from x itself", flatInput && apart && w != small && shape.name == input.name, { $0.flat = true }),
				("a bound's open outputs read at fixed distances", fixedSmall && w == small, { $0.fixed = true }),
				("a bound's open outputs from a list", listSmall && w == small && smallListed(wholeSource) != nil, { $0.listed = true }),
				("the one launch's operands taken by hand", w == small && (shape.name == input.name ? nearSmallIn : nearSmall), { $0.near = true }),
			]
			for (name, wanted, change) in forms where wanted && faster == true && (!plan.again.isEmpty || name.hasPrefix("a bound") || name.hasPrefix("the one launch") || name.hasSuffix("read ahead")) {
				// These cut the products of the two passes: without them nothing would change, and the comparison would hold for the plan as it is.
				guard form.split || !(name.hasPrefix("z in groups") || name.hasPrefix("lighter groups") || name.hasPrefix("the first product's sums")) else {
					say("W=\(w), \(name): not used, the passes have no product each")
					continue
				}
				var other = form
				change(&other)
				guard (other.lean == nil || other.near) && (other.leanLater == nil || other.nearLater) else {
					say("W=\(w), \(name): not used, no operands taken by hand")
					continue
				}
				guard !other.flat || other.near && other.nearLater else {
					say("W=\(w), \(name): not used, a product reads by the tensors")
					continue
				}
				guard !name.hasSuffix("by hand") || (w == small ? smallFits : form.split && nearFits(shape, other)) else {
					say("W=\(w), \(name): not used, other places or another text")
					continue
				}
				let next = makePlan(shape, w: w, form: other)
				guard other.wholeLater == form.wholeLater || (next.lists.last ?? 0) > 0 else {
					say("W=\(w), \(name): not used, the pass has no list")
					continue
				}
				guard !name.contains("product's array") || (name.hasPrefix("z's") ? next.placed.last : next.placed.first).flatMap({ $0 }) != nil else {
					say("W=\(w), \(name): not used, the pass has no product or no list by itself")
					continue
				}
				let wrong = attempt { try difference(next, layers) ?? "" }
				if wrong == "" { (plans[w], form) = (next, other) }
				say("W=\(w), \(name): " + (wrong == "" ? "bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
			}
			say("W=\(w): " + (differs == "" ? "bit-exact on \(layers.count) layers" : differs ?? "a launch failed")
				+ (faster == true ? ", serves" : ", present kernel stays"))
			if faster == true, w == small, shape.name == input.name, smallZPlace != 0 {
				let served = plans[w] ?? plan, wrong = attempt { try piecesDiffer(served, layers) ?? "" }
				if wrong != "" { plans[w]?.cut = [] }
				say("W=\(w), z in a launch of its own: " + (wrong == "" ? "bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
			}
			// The same product, and less of it formed again. First with an array of the list's own.
			let place = form.place
			form.place = false
			if faster == true, shape.name == query.name, gateEnabled {
				for into in place ? [false, true] : [false] where !into || gates[w] != nil {
					form.place = into
					let next = makePlan(shape, w: w, form: form, gates: true), wrong = attempt { try gatesDiffer(next, plan, layers) ?? "" }
					if wrong == "" { gates[w] = next }
					say("W=\(w), absorbing gates\(into ? ", open outputs into the product's array" : ""): " + (wrong == "" ? "query and sigmoid of the gate bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
				}
				if gates[w] != nil, gateLater, w != small {
					for into in place ? [false, true] : [false] where !into || gates[w]?.inParts == true {
						var other = form
						(other.split, other.place, other.placeLast) = (true, into, into)
						let halves = makePlan(queryHalves, w: w, form: other, gates: true), wrong = attempt { try gatesDiffer(halves, plan, layers) ?? "" }
						if wrong == "" { gates[w] = halves }
						say("W=\(w), the gate by itself\(into ? ", open outputs into the product's array" : ""): " + (wrong == "" ? "query and sigmoid of the gate bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
					}
				}
			}
			// Other texts of its two products, each on top of what serves (from `b96c38af`, iwantaname21).
			if shape.name == query.name, let halves = gates[w], halves.inParts, nearQuery || nearGate, (w == 104 && form.local == nil) || (w == 128 && form.local == 4) {
				var last = form
				(last.split, last.place, last.placeLast) = (true, halves.placed.first.flatMap { $0 } != nil, halves.placed.last.flatMap { $0 } != nil)
				let more: [(name: String, wanted: Bool, change: (inout Form) -> Void)] = [
					("the query's operands taken by hand", nearQuery, { $0.near = true }),
					("the gate's operands taken by hand", nearGate, { $0.nearLater = true }),
					("the gate's operands lean", leanGate128 && w == 128, { $0.leanLater = "regHalfRegisters" }),
				]
				for (name, wanted, change) in more where wanted {
					var other = last
					change(&other)
					guard other.leanLater == nil || other.nearLater, nearFits(queryHalves, other) else {
						say("W=\(w), \(name): not used, other places or another text")
						continue
					}
					let next = makePlan(queryHalves, w: w, form: other, gates: true), wrong = attempt { try gatesDiffer(next, plan, layers) ?? "" }
					if wrong == "" { (gates[w], last) = (next, other) }
					say("W=\(w), \(name): " + (wrong == "" ? "query and sigmoid of the gate bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
				}
			}
			guard faster == true, shape.name == output.name, absorbEnabled, shape.lists[0] > 0 else { continue }
			var residual = form
			if directOutput && w == 128 && form.counts { residual.direct = true }
			let span = residual.direct ? 256 : absorbSpan, next = makePlan(shape, w: w, form: residual, absorb: span), wrong = attempt { try residualDiffers(next, plan, layers) ?? "" }
			if wrong == "" { absorbing[w] = next }
			say("W=\(w), absorbing in lists of \(span): " + (wrong == "" ? "residuals bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
			// Forms of these launches alone, each on top of those that held.
			let more: [(name: String, wanted: Bool, change: (inout Form) -> Void)] = [
				("eight tiles across", absorbAcross && w == 128, { $0.across = 8 }),
				("a fourth SIMD group for three tiles", absorbHelped && w == 104 && residual.local == nil, { $0.helped = 3 }),
				("an eighth SIMD group for seven tiles", absorbHelped128 && w == 128 && residual.local == nil, { $0.helped = 7 }),
				("two a turn", (w == 128 ? absorbTwos : w == 104 && absorbTwos104) && turns && form.counts, { $0.batch = 2 }),
				("open outputs into the product's array", placeOut && form.counts, { $0.place = true }),
				("operands taken by hand", nearOut && residual.local == nil, { $0.near = true }),
				("operands lean", leanOut104 && w == 104, { $0.lean = "boundHalf" }),
				("rows from x itself", flatOutput && residual.local == nil, { $0.flat = true }),
			]
			for (name, wanted, change) in more where wanted && absorbing[w] != nil {
				var other = residual
				change(&other)
				guard other.near ? nearFits(shape, other) : !other.flat, other.lean == nil || other.near && boundLayout() else {
					say("W=\(w), absorbing, \(name): not used, other places or another text")
					continue
				}
				let next = makePlan(shape, w: w, form: other, absorb: span), wrong = attempt { try residualDiffers(next, plan, layers) ?? "" }
				if wrong == "" { (absorbing[w], residual) = (next, other) }
				say("W=\(w), absorbing, \(name): " + (wrong == "" ? "residuals bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
			}
		}
		if shape.name == output.name, absorbEnabled, smallAbsorbEnabled, CBv2CopiedWide.widths.contains(small) {
			// Here the present kernel is the exact one.
			let next = makePlan(shape, w: small, form: Form(steps: roundingSteps()), absorb: shape.n), wrong = attempt { try residualDiffers(next, nil, layers) ?? "" }
			if wrong == "" { absorbing[small] = next }
			say("W=\(small), absorbing: " + (wrong == "" ? "residuals bit-exact on \(layers.count) layers, serves" : wrong ?? "a launch failed"))
		}
		guard !plans.isEmpty || !absorbing.isEmpty else { return }
		if before != nil {
			lock.withLock {
				for (w, plan) in plans { states[shape.name]?.plans[w] = plan }
				for (w, plan) in gates { states[shape.name]?.gates[w] = plan }
			}
			return
		}
		lock.withLock {
			states[shape.name] = State(
				layers: Dictionary(uniqueKeysWithValues: layers.map { (ObjectIdentifier($0.linear), $0) }), plans: plans, absorbing: absorbing,
				gates: gates, stream: .default)
		}
		say("tables \((layers.count * shape.tableBytes) >> 20) MiB")
	}

	/// What serves now, in the arrays of `outputs`. `sums`: the octet sums, for the layers whose caller has them.
	private static func present(_ plan: Plan, _ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> [MLXArray] {
		let shape = plan.shape
		if let values = layer.values { return [layer.linear, values].compactMap { Qwen4ExpWideWindow.applyWideQ8($0, x, plain: true) } }
		if let beside = layer.beside[plan.w] {
			let y = Qwen4ExpAccelQ8.queryApart(layer.linear, layer.bank[2], x, k: shape.k, n: shape.n, beside: beside)
			return y.map { $0.parts + $0.beside } ?? []
		}
		guard plan.inParts else {
			return Qwen4ExpWideWindow.applyWideQ8(layer.linear, x, plain: true, sums: layer.summed ? sums : nil).map { [$0] } ?? []
		}
		return Qwen4ExpAccelQ8.apart(layer.linear, layer.bank[2], x, k: shape.k, n: shape.n, checking: true)?.parts ?? []
	}

	/// What differs, on every layer and every kind of `probes`; nil: nothing.
	private static func difference(_ plan: Plan, _ layers: [Layer]) throws -> String? {
		let shape = plan.shape, kinds = probes(w: plan.w, shape), sums = kinds.map { octetSums($0.x) }
		try checkedEval(kinds.map(\.x) + sums)
		for (i, layer) in layers.enumerated() {
			var equal = [MLXArray](), names = [String]()
			for (kind, octets) in zip(kinds, sums) {
				let now = present(plan, layer, kind.x, octets), next = outputs(plan, kind.x, layer)
				guard !now.isEmpty, now.count == next.count else { return "no output" }
				equal += zip(now, next).map(alike)
				names += now.map { _ in kind.name }
			}
			try checkedEval(equal)
			if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "projection \(i) differs on \(names[j])" }
		}
		return nil
	}

	/// The input's two launches of `cut` against the one of `plan`, on every layer and every kind of `probes`; nil: no difference.
	private static func piecesDiffer(_ plan: Plan, _ layers: [Layer]) throws -> String? {
		let kinds = probes(w: plan.w, plan.shape)
		try checkedEval(kinds.map(\.x))
		for (i, layer) in layers.enumerated() {
			var equal = [MLXArray]()
			for kind in kinds {
				guard let one = plan(kind.x, layer.bank, layer.tables), let two = plan.pieces(kind.x, layer.tables), let z = two.z([two.y]) else { return "no output" }
				equal.append(alike(one[0..., 0..., 0 ..< 8192], two.y[0..., 0..., 0 ..< 8192]))
				equal.append(alike(one[0..., 0..., 8192 ..< 12_288], z))
				equal.append(alike(one[0..., 0..., 12_288...], two.y[0..., 0..., 12_288...]))
			}
			try checkedEval(equal)
			if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "projection \(i) differs on \(kinds[j / 3].name)" }
		}
		return nil
	}

	/// Whether `plan` is faster than what serves now. Each projection reads the output of the one before, as in a
	/// round, where it is alone between barriers. Plain normal values leave 8 % of an output's values open, real inputs somewhat more (above).
	private static func race(_ plan: Plan, _ layers: [Layer]) throws -> Bool {
		let shape = plan.shape, apart = plan.inParts || layers[0].beside[plan.w] != nil
		let xs = (0 ..< 2).map { i -> MLXArray in
			let v: MLXArray = MLXRandom.normal([1, plan.w, shape.k], key: MLXRandom.key(UInt64(0x5351_0000 + plan.w * 4 + i))) * Float(0.25)
			return contiguous(v.asType(.bfloat16))
		}
		let sums = xs.map(octetSums), zero = MLXArray(Float(0)).asType(.bfloat16)
		try checkedEval(xs + sums + [zero])
		return try Qwen4ExpKernelChoice.preferAlternative(
			"settled \(shape.name) \(plan.w)", outputs: 5 * (apart ? 2 : 1), trials: 12, cutoff: 0.97
		) { settled, t in
			var out = [MLXArray](), last: MLXArray?
			for j in 0 ..< 5 {
				let layer = layers[(5 * t + j) % layers.count], x = last.map { xs[j % 2] + $0[0, 0, 0] * zero } ?? xs[j % 2]
				let y = settled ? outputs(plan, x, layer) : present(plan, layer, x, sums[j % 2])
				guard let end = y.last else { return [] }
				last = y.count == 1 ? end : depends(input: end, dependencies: Array(y.dropLast()))
				// [q, k, gates] and v are one array here and two in the present form: one of each part's kind, so that both arms count alike.
				out += y.count == 1 ? [end] : [y[0], last!]
			}
			return out
		}
	}

	/// A residual for `branch`: `size` times as large, row by row. `one`: a single stream of a row takes the branch, as in the model, where
	/// the other three get next to nothing. Else all four do.
	static func sink(for branch: MLXArray, size: MLXArray, one: Bool, _ seed: Int) -> Sink {
		func normal(_ width: Int, _ i: Int) -> MLXArray {
			MLXRandom.normal([1, branch.dim(1), width], key: MLXRandom.key(UInt64(0x5351_A000 + seed * 2 + i)))
		}
		let finite = which(isFinite(branch), branch, MLXArray(Float(0)).asType(.bfloat16)).asType(.float32)
		let level: MLXArray = minimum(sqrt(finite.square().mean(axis: -1, keepDims: true)), Float(0x1p40)) * size
		let hyper: MLXArray = normal(4 * output.n, 0) * level
		let own = normal(4, 1)
		let gates: MLXArray = one ? which(own .== own.max(axis: -1, keepDims: true), Float(1), Float(0.02)) : sigmoid(own) * Float(2)
		return Sink(hyper: contiguous(hyper.asType(.bfloat16)), injection: contiguous(gates.asType(.bfloat16)))
	}

	/// The branch as `exact` makes it; nil: as the present kernel at the width of `plan` does.
	private static func branch(_ exact: Plan?, _ plan: Plan, _ layer: Layer, _ x: MLXArray, _ sums: MLXArray) -> MLXArray? {
		exact.map { $0(x, layer.bank, layer.tables) } ?? present(plan, layer, x, sums).first
	}

	/// What differs in the residual that the serving injection makes from `plan`'s branch and from `exact`'s, on every layer and every kind
	/// of `probes`; nil: nothing. The branches have to differ somewhere, or nothing was tested.
	private static func residualDiffers(_ plan: Plan, _ exact: Plan?, _ layers: [Layer]) throws -> String? {
		let kinds = probes(w: plan.w, plan.shape), sums = kinds.map { octetSums($0.x) }
		try checkedEval(kinds.map(\.x) + sums)
		var skipped = false
		for (i, layer) in layers.enumerated() {
			var equal = [MLXArray](), moved = [MLXArray]()
			for (j, kind) in kinds.enumerated() {
				guard let y = branch(exact, plan, layer, kind.x, sums[j]) else { return "no output" }
				// From far below the branch to far above it.
				let spread: MLXArray = exp(MLXRandom.normal([1, plan.w, 1], key: MLXRandom.key(UInt64(0x5351_B000 + i * 8 + j))) * Float(2))
				let sink = sink(for: y, size: spread, one: j % 2 == 1, i * 8 + j)
				guard let a = plan(kind.x, layer.bank, layer.tables, sink),
					let want = Qwen4ExpHCFused.wideInjected(hyper: sink.hyper, branch: y, injection: sink.injection),
					let got = Qwen4ExpHCFused.wideInjected(hyper: sink.hyper, branch: a, injection: sink.injection) else { return "no residual" }
				equal.append(alike(want, got))
				moved.append((a.view(dtype: .uint16) .!= y.view(dtype: .uint16)).any())
			}
			try checkedEval(equal + moved)
			if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return "the residual of projection \(i) differs on \(kinds[j].name)" }
			skipped = skipped || moved.contains { $0.item(Bool.self) }
		}
		return skipped ? nil : "nothing absorbed"
	}

	/// What differs in the query, the keys beside it and the gate's sigmoid between `plan`, which leaves gates open, and `exact`, on every
	/// layer and every kind of `probes`; nil: nothing. Some gate has to differ, or nothing was tested. Before that, for every bf16 number:
	/// the kernel's sigmoid has to be the engine's, and must not fall from one finite number to the next larger one.
	private static func gatesDiffer(_ plan: Plan, _ exact: Plan, _ layers: [Layer]) throws -> String? {
		let w = plan.w, kinds = probes(w: w, plan.shape)
		let every = MLXArray(Array(UInt16.min ... UInt16.max)).view(dtype: .bfloat16)
		let numbers = gateKernel.prepare(grid: (65536, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[65536]], outputDTypes: [.bfloat16])
		guard let own = numbers([every]).first else { return "no sigmoid" }
		let holds = alike(sigmoid(every), own)
		try checkedEval(kinds.map(\.x) + [holds, own])
		guard holds.item(Bool.self) else { return "another sigmoid" }
		// From the lowest finite number to -0, then from 0 to the largest. The values lie in 0 ... 1, where bf16 bits rise with the value.
		let bits = own.view(dtype: .uint16).asArray(UInt16.self)
		var last: UInt16 = 0
		for i in Array(stride(from: 0xFF7F, through: 0x8000, by: -1)) + Array(0 ... 0x7F7F) {
			guard bits.count == 65536, bits[i] >= last, bits[i] <= 0x3F80 else { return "the sigmoid falls" }
			last = bits[i]
		}
		/// The query, the gate, what runs beside them.
		func parts(_ plan: Plan, _ x: MLXArray, _ layer: Layer) -> [MLXArray] {
			let y = outputs(plan, x, layer)
			guard y.count == 1 else { return y }
			// One array, in the checkpoint's order: 256 of the query and 256 of the gate, head after head.
			return y[0].reshaped([w, y[0].dim(2) / 512, 2, 256]).split(parts: 2, axis: 2).map { contiguous($0) }
		}
		var skipped = false
		for (i, layer) in layers.enumerated() {
			var equal = [MLXArray](), names = [String](), moved = [MLXArray]()
			for kind in kinds {
				let now = parts(exact, kind.x, layer), next = parts(plan, kind.x, layer)
				guard now.count >= 2, now.count == next.count else { return "no output" }
				for (j, (a, b)) in zip(now, next).enumerated() {
					equal.append(j == 1 ? alike(sigmoid(a), sigmoid(b)) : alike(a, b))
					names.append((j == 0 ? "the query" : j == 1 ? "the gate's sigmoid" : "a key") + " of projection \(i) differs on \(kind.name)")
				}
				moved.append((now[1].view(dtype: .uint16) .!= next[1].view(dtype: .uint16)).any())
			}
			try checkedEval(equal + moved)
			if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { return names[j] }
			skipped = skipped || moved.contains { $0.item(Bool.self) }
		}
		return skipped ? nil : "nothing absorbed"
	}

	/// Weight, scales and biases, if the shape is right and every scale and bias is 0 or in the range the bound was proved for.
	private static func checked(_ shape: Shape, _ q: QuantizedLinear, n: Int? = nil) -> [MLXArray]? {
		guard ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self), q.bits == 8, q.groupSize == 64, q.mode == .affine, q.bias == nil,
			q.weight.shape == [n ?? shape.n, shape.k / 4], q.weight.dtype == .uint32, q.scales.shape == [n ?? shape.n, shape.groups], q.scales.dtype == .bfloat16,
			let b = q.biases, b.shape == q.scales.shape, b.dtype == .bfloat16 else { return nil }
		let inside = [q.scales, b].map { v -> MLXArray in
			let size: MLXArray = abs(v.asType(.float32))
			return ((size .== 0) .|| ((size .>= Float(0x1p-40)) .&& (size .<= Float(256)))).all()
		}
		guard (try? checkedEval(inside)) != nil, inside.allSatisfy({ $0.item(Bool.self) }) else { return nil }
		return [q.weight, q.scales, b]
	}

	/// Equal bits; any NaN equals any other.
	static func alike(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
		guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16 else { return MLXArray(false) }
		return ((a.view(dtype: .uint16) .== b.view(dtype: .uint16)) .|| (isNaN(a) .&& isNaN(b))).all()
	}

	/// Sums of eight neighbours [W, K / 8] in the engine's order.
	private static func octetSums(_ x: MLXArray) -> MLXArray {
		let v = x.asType(.float32).reshaped([x.dim(1), x.dim(2) / 8, 8])
		var s: MLXArray = v[0..., 0..., 0]
		for j in 1 ..< 8 { s = s + v[0..., 0..., j] }
		return contiguous(s)
	}

	/// Plain values, sizes spread over 2^24, sums that cancel, zeros of both signs with empty groups, one value for a whole row, and
	/// values from the ends of the range, infinities and NaN in some rows.
	static func probes(w: Int, _ shape: Shape) -> [(name: String, x: MLXArray)] {
		let k = shape.k, groups = shape.groups
		func normal(_ i: Int) -> MLXArray { MLXRandom.normal([1, w, k], key: MLXRandom.key(UInt64(0x5351_8000 + w * 16 + i))) }
		func pick(_ i: Int, _ shape: [Int]) -> MLXArray { MLXRandom.uniform(0.0 ..< 1.0, shape, key: MLXRandom.key(UInt64(0x5351_C000 + w * 16 + i))) }
		let spread: MLXArray = exp(pick(0, [1, w, k]) * Float(16.6) - Float(11))
		let half: MLXArray = normal(2).reshaped([1, w, k / 2, 2])[0..., 0..., 0..., 0 ..< 1]
		let nudge: MLXArray = which(pick(1, [1, w, k / 2, 1]) .< Float(0.1), Float(-1.0078125), Float(-1))
		let cancel: MLXArray = concatenated([half, half * nudge], axis: 3).reshaped([1, w, k])
		let empty: MLXArray = repeated(which(pick(2, [1, w, groups]) .< Float(0.3), Float(0), Float(1)), count: 64, axis: 2)
		let zeros: MLXArray = which(pick(3, [1, w, k]) .< Float(0.5), Float(0), normal(3)) * empty * which(pick(4, [1, w, k]) .< Float(0.5), Float(-1), Float(1))
		let level: MLXArray = broadcast(normal(5)[0..., 0..., 0 ..< 1], to: [1, w, k])
		// Subnormals, small values, 2^60, a large and the largest value; then infinities and NaN, each in one row of eight.
		var ends = (normal(4) * Float(0.25)).asType(.bfloat16)
		let chosen: MLXArray = pick(6, [1, w, k]) + which(pick(7, [1, w, 1]) .< Float(0.5), Float(1), Float(0))
		for (i, bits) in ([0x0001, 0x0080, 0x8D00, 0x5D80, 0xFB00, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0] as [UInt16]).enumerated() {
			let row: MLXArray = (MLXArray(0 ..< Int32(w)).reshaped([1, w, 1]) % 8) .== Int32(i % 8)
			let here: MLXArray = (chosen .>= Float(i) * Float(1e-3)) .&& (chosen .< Float(i + 1) * Float(1e-3))
			ends = which(i < 5 ? here : here .&& row, MLXArray([bits]).view(dtype: .bfloat16), ends)
		}
		return [
			("plain values", normal(0) * Float(0.25)), ("spread sizes", normal(1) * spread), ("cancelling sums", cancel), ("zeros", zeros),
			("level rows", level), ("the ends of the range", ends),
		].map { ($0.0, contiguous($0.1.asType(.bfloat16))) }
	}

	// MARK: Metal

	// The bound counts every rounding of both orders in units of 2^-24. For a row x and an output with weights w = s c + b it is a sum over
	// the groups g of 64 columns, split by node p = g % 4 of the engine's tree (its lanes 8 p ... 8 p + 7):
	//   |x| |w|                          norms, for the terms of both orders,
	//   |s| (255 octet sums + products)  what the octet sums and the matrix units can lose,
	//   |b| (octet sums of x)            the engine's bias terms,
	//   |b + 128 s| |sum x|              the product's.
	// JOIN neighbouring groups share their factors. No term is negative, and for two groups
	//   r c + r' c'  <=  sqrt(r r + r' r') sqrt(c c + c' c')      the norms,
	//   r c + r' c'  <=  (r + r') max(c, c')                      the other lines.
	// `lim` holds the row factors, `caps` the column factors, both rounded up after that: K / 64 / JOIN of each kind, one kind after the other,
	// for a row and for an output. The nodes' parts are only ever added, so the kernels take any split of the product of the two. The sizes of
	// the running sums are added there.

	private static let tableSource = """
const uint g = thread_position_in_grid.x, n = thread_position_in_grid.y, j = n & 31u;
constexpr uint G = uint(K / 64), Kind = G / uint(JOIN);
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
#if PAIRS
// In every 16 groups the four steps and the four groups of a step change places: a lane of a list reads its four pairs as one uint4.
static_assert(G % 16u == 0u, "whole blocks of 16 groups");
((device bfloat2*)co)[(uint(N) + from) * G + (g & ~15u) + (g & 3u) * 4u + ((g >> 2u) & 3u)] = bfloat2(s16, b16);
#endif
// up to the next bf16, after a margin for the FP32 steps above
#define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
float scale = fabs(s), plain = fabs(b), shifted = fabs(fma(s, 128.0f, b));
for (ushort i = 1; i < JOIN; i *= 2) {
  square += simd_shuffle_xor(square, i);
  scale = max(scale, simd_shuffle_xor(scale, i));
  plain = max(plain, simd_shuffle_xor(plain, i));
  shifted = max(shifted, simd_shuffle_xor(shifted, i));
}
if (g % uint(JOIN) != 0u) return;
device bfloat* to = caps + n * 4u * Kind + g / uint(JOIN);
to[0] = UP16(sqrt(square));
to[Kind] = UP16(scale);
to[2u * Kind] = UP16(plain);
to[3u * Kind] = UP16(shifted);
"""

	/// In front of `rowsSource`: threadgroups past the rows read 4 MB of the codes, a word of every 128 bytes. No thread has the place that the store
	/// asks for, but the compiler cannot know that and has to leave the reads in.
	private static let aheadSource = """
if (thread_position_in_grid.y >= uint(ROWS)) {
  const device uint* next = (const device uint*)codes;
  uint got = 0u;
  for (uint at = (thread_position_in_grid.y - uint(ROWS)) * 256u + thread_position_in_grid.x; at < 32768u; at += uint(MORE) * 256u) got |= next[at << 5u] ^ 0x9e3779b9u;
  if (got == 0x12345678u && thread_position_in_grid.y == 0x7f4a7c15u) xp[0] = bfloat(0);
  return;
}

"""

	/// One thread takes eight neighbouring values of x, a SIMD group four groups of 64.
	private static let rowsSource = """
const uint lane = thread_index_in_simdgroup;
const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
constexpr uint G = uint(K / 64), Kind = G / uint(JOIN);
const uint block = m / uint(R), t = m % uint(R);
const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);
*(device uint4*)(xp + (block * G + g) * uint(64 * R) + (o / 4u) * uint(32 * R) + t * 32u + (o % 4u) * 8u) = raw;
// the engine's octet sum
const float4 a = float4(as_type<bfloat4>(raw.xy)), b = float4(as_type<bfloat4>(raw.zw));
const float s2 = a.x + a.y, s3 = s2 + a.z, s4 = s3 + a.w, s5 = s4 + b.x, s6 = s5 + b.y, s7 = s6 + b.z, s = s7 + b.w;
if (m < uint(W)) sp[m * uint(K / 8) + j] = s;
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
float half_mass = mass;      // of the 32 columns the matrix units take at once
half_mass += simd_shuffle_xor(half_mass, 1);
half_mass += simd_shuffle_xor(half_mass, 2);
SUM8(mass) SUM8(along) SUM8(times) SUM8(total) SUM8(ao) SUM8(pre) SUM8(walk) LOW8(fine)
// The matrix units, in any order: a rounding at spacing v uses up a value that is no multiple of v and loses v / 2 at most.
// 2^eh: half the largest spacing that sums up to 128 half_mass can have, in units of 2^-24; all smaller ones count once more.
const uint eh = (as_type<uint>(half_mass * (128.0f + 0x1p-3f)) >> 23u);
const uint4 hu = select(uint4(0u), uint4(1u), cu + 16u < eh) + select(uint4(0u), uint4(1u), cu + 17u < eh);
const uint4 hw = select(uint4(0u), uint4(1u), cw + 16u < eh) + select(uint4(0u), uint4(1u), cw + 17u < eh);
const float off = float(hu.x + hu.y + hu.z + hu.w + hw.x + hw.y + hw.z + hw.w);
float cost = off == 0.0f ? 0.0f : off * as_type<float>(eh << 23u);
SUM8(cost)
const bool whole = mass < 16777216.0f * UNIT(fine);
const float bias = 2.0f * fabs(total) + (whole ? 0.0f : 3.0f * along + walk);
// the factors of JOIN groups, lane 0 of 8 with the same lane of the next group
float4 r = float4(ao, pre + cost, times + walk, bias);
for (ushort i = 8; i < 8 * JOIN; i *= 2) r += simd_shuffle_xor(r, i);
if (o == 0u) {
  if (m < uint(W) && g % uint(JOIN) == 0u) {
    #define UP16(v) as_type<bfloat>(ushort((as_type<uint>((v) * (1.0f + 0x1p-10f)) + 0xffffu) >> 16))
    device bfloat* to = lim + m * 4u * Kind + g / uint(JOIN);
    to[0] = UP16(sqrt(r.x));
    to[Kind] = UP16(r.y);
    to[2u * Kind] = UP16(r.z);
    to[3u * Kind] = UP16(r.w);
  }
  gx[(block * G + g) * uint(R) + t] = total;
}
const bool odd = simd_any(!inside);
if (lane == 0u) wild[m * uint(K / 256) + i] = odd ? 1 : 0;
"""

	/// Which of four outputs with the bounds `lo` and `hi` leave the residual alone: both ends give the same bits in all four streams. Every step
	/// of the injection is monotone, so the exact value gives those bits too. `h`, `g`: the row's residual at these outputs, its gates.
	static let absorbedSource = """
inline bool4 absorbed(bfloat4 lo, bfloat4 hi, const device bfloat* h, const device bfloat* g) {
  bool4 same = isfinite(lo) && isfinite(hi);
  _Pragma("clang loop unroll(full)")
  for (uint s = 0; s < 4u; ++s) {
    const bfloat4 r = *(const device bfloat4*)(h + s * 2048u), pa = lo * g[s], pb = hi * g[s];
    const ushort4 a = as_type<ushort4>(bfloat4(r + pa)), b = as_type<ushort4>(bfloat4(r + pb)), size = a & ushort(0x7fff);
    same = same && a == b && size != ushort4(0) && size < ushort4(0x7f80);
  }
  return same;
}

"""

	/// Which of four gates with the bounds `lo` and `hi` go through the output gate as the exact one would: those with one sigmoid at both ends,
	/// which never falls in between. `same`: the settled ones, `bounded`: D is a bound.
	private static let gateSource = """
// MLX's Sigmoid on bf16, as every reader of the gate has it: exp in FP32, each result rounded to bf16.
inline bfloat gate_sigmoid(bfloat x) {
  const bfloat e = bfloat(metal::precise::exp(metal::abs(float(x)))); const bfloat y = bfloat(1) / (bfloat(1) + e);
  return (x < bfloat(0)) ? y : bfloat(1) - y;
}
inline bool4 gate_absorbed(bfloat4 lo, bfloat4 hi, bool4 same, bool4 bounded) {
  const bool4 open = !same && bounded && isfinite(lo) && isfinite(hi);
  // One after the other: rarely are two of four open.
  const uint4 bit = select(uint4(0u), uint4(1u, 2u, 4u, 8u), open);
  for (uint left = bit.x | bit.y | bit.z | bit.w; left != 0u; left &= left - 1u) {
    const uint j = ctz(left);
    const bfloat l = j < 2u ? (j == 0u ? lo.x : lo.y) : (j == 2u ? lo.z : lo.w), h = j < 2u ? (j == 0u ? hi.x : hi.y) : (j == 2u ? hi.z : hi.w);
    if (as_type<ushort>(gate_sigmoid(l)) == as_type<ushort>(gate_sigmoid(h))) same = same || uint4(j) == uint4(0u, 1u, 2u, 3u);
  }
  return same;
}

"""

	private static let gateKernel = MLXFast.metalKernel(
		name: "qwen4_settled_gate", inputNames: ["x"], outputNames: ["y"],
		source: "const uint i = thread_position_in_grid.x; y[i] = gate_sigmoid(x[i]);", header: "using namespace metal;\n" + gateSource, ensureRowContiguous: true)

	static let matrixHeader = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

"""

	/// The end of a node in `productSource`, and of the loop over them.
	private static func servedLevels(_ local: Bool) -> String { """
  EACH size[c] += LARGEST(tot[c]);
  // Levels 4 and 5 of the tree: nodes 0 + 1, nodes 2 + 3, then both.
  if ((p & 1u) == 0u) {
    \(local ? "EACH ev[c] = tot[c];" : "EACH hold[(p / 2u * C + c) * 32u] = tot[c];")
  } else {
    EACH {
      \(local ? "const float4 l = ev[c] + tot[c];" : "const float4 l = hold[(p / 2u * C + c) * 32u] + tot[c];")
      size[c] += 2.0f * LARGEST(l);      // this level of the tree, in both orders
      \(local ? "if (p == 1u) first[c] = l; else first[c] += l;" : "if (p == 1u) hold[c * 32u] = l; else hold[c * 32u] += l;")
    }
  }
}
""" }
	/// Which tile a SIMD group of `productSource` forms.
	private static let servedTiles = """
#ifdef LIGHT
// Tiles counted down the rows, then along the outputs: TILES a threadgroup, from group FROM on LAST. A SIMD group without one is done.
constexpr uint Blocks = uint(W + 15) / 16u, From = uint(FROM);
const uint group = threadgroup_position_in_grid.x;
const uint at = (group < From ? group * uint(TILES) : From * uint(TILES) + (group - From) * uint(LAST)) + own;
if ((group >= From && own >= uint(LAST)) || at >= Blocks * uint(NY / 32)) return;
const uint mt = at % Blocks, nt = uint(NT0) + at / Blocks;
#elif defined(ACROSS)
const uint mt = threadgroup_position_in_grid.y, nt = uint(NT0) + threadgroup_position_in_grid.x * uint(TILES) + own;
#else
const uint mt = threadgroup_position_in_grid.x * uint(TILES) + own, nt = uint(NT0) + threadgroup_position_in_grid.y;
#endif
"""
	/// Threadgroups of `tiles` tiles with one SIMD group more: `form` in `productSource`. The first ones form a tile each but for the last turns of its node 3,
	/// which the one behind them forms for all and hands over with the sizes.
	struct Helped: Sendable {
		let tiles: Int
		/// In place of these parts of the served text: which tiles, what waits, the head of the loop over the nodes, its turns, and the end of a node and of
		/// that loop.
		let places: String, nodes: String, node: String, turns: String, levels: String

		/// The threadgroups for `all` tiles. Seven tiles: with empty ones, `places` below.
		func count(_ all: Int) -> Int {
			let need = (all + tiles - 1) / tiles
			return tiles == 7 && need > 64 ? 64 + 24 + (need - 64) / 4 : need
		}

		/// `there`: where the one SIMD group's results lie, for the others to compare with their own.
		private static let waiting = """
threadgroup float4 last_[C * 32 * TILES];
threadgroup float extent_[C * 32 * TILES];
threadgroup uint4 there[32];
"""
		private static let handed = """
if (!owner) there[lane] = uint4(mi[0], mi[1], mi[2], mi[3]) * 32u + uint4(ni[0], ni[1], ni[2], ni[3]);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!owner || start + own >= All) return;
"""
		static let forms: [Int: Helped] = [
			3: Helped(
				tiles: 3,
				// Counted down the rows, then along the outputs.
				places: """
static_assert(TILES == 3, "three nodes a SIMD group");
constexpr uint Blocks = uint(W + 15) / 16u, All = Blocks * uint(NY / 32);
const uint start = threadgroup_position_in_grid.x * uint(TILES);
const bool owner = own < uint(TILES);
""",
				nodes: "float4 tot[C], hold[C];\n" + waiting,
				node: """
for (uint q = 0; q < 3u; ++q) {
  const uint p = owner ? q : 3u, tile = min(start + (owner ? own : q), All - 1u), mt = tile % Blocks, nt = uint(NT0) + tile / Blocks;
  if (!owner) { EACH size[c] = 0.0f; }
  EACH tot[c] = 0.0f;
""",
				turns: "uint i = 0; i < G / 4u; ++i",
				levels: """
  EACH size[c] += LARGEST(tot[c]);
  // The tree as in `servedLevels`: nodes 0 + 1, nodes 2 + 3, then both.
  if (!owner) {
    EACH { last_[(q * C + c) * 32u + lane] = tot[c]; extent_[(q * C + c) * 32u + lane] = size[c]; }
  } else if (q == 0u) {
    EACH hold[c] = tot[c];
  } else if (q == 1u) {
    EACH { hold[c] += tot[c]; size[c] += 2.0f * LARGEST(hold[c]); }
  }
}

""" + handed + """

const uint mt = (start + own) % Blocks, nt = uint(NT0) + (start + own) / Blocks;
EACH {
  const float4 l = tot[c] + last_[(own * C + c) * 32u + lane];
  size[c] += extent_[(own * C + c) * 32u + lane] + 2.0f * LARGEST(l);
  hold[c] += l;
}
"""),
			7: Helped(
				tiles: 7,
				// Counted along the outputs, then down the rows. The GPU deals eight neighbouring threadgroups at a time to four clusters of ten cores in turn, and
				// a core has places for two of these: the first 64 give each cluster 16, the others go evenly into four more eights, whose rest is empty.
				places: """
constexpr uint Words = uint(NY / 32), All = uint(W + 15) / 16u * Words, Rest = (All + 6u) / 7u - 64u;
static_assert(TILES == 7 && All > 7u * 64u && Rest >= 4u && Rest <= 16u, "at most two threadgroups a core");
const uint group = threadgroup_position_in_grid.x, eight = group < 64u ? 0u : (group - 64u) / 8u, among = group & 7u;
if (group >= 64u && among >= Rest / 4u + (eight < Rest % 4u ? 1u : 0u)) return;
const uint start = (group < 64u ? group : 64u + eight * (Rest / 4u) + min(eight, Rest % 4u) + among) * uint(TILES);
const bool owner = own < uint(TILES);
""",
				nodes: "float4 tot[C], hold[C], two[C];\n" + waiting,
				node: """
for (uint q = 0; q < 7u; ++q) {
  // Half nodes: 0 to 6 of its own tile, or the last one of tile q.
  const uint p = owner ? q >> 1u : 3u, from = owner ? (q & 1u) * (G / 8u) : G / 8u, tile = min(start + (owner ? own : q), All - 1u);
  const uint mt = tile / Words, nt = uint(NT0) + tile % Words;
  if (!owner) { EACH { size[c] = 0.0f; tot[c] = 0.0f; } } else if ((q & 1u) == 0u) { EACH tot[c] = 0.0f; }
""",
				turns: "uint i = from; i < from + G / 8u; ++i",
				levels: """
  if (!owner) {
    EACH { last_[(q * C + c) * 32u + lane] = tot[c]; extent_[(q * C + c) * 32u + lane] = size[c]; }
  } else if ((q & 1u) != 0u) {
    EACH size[c] += LARGEST(tot[c]);
    if (q == 1u) { EACH hold[c] = tot[c]; }
    else if (q == 3u) { EACH { hold[c] += tot[c]; size[c] += 2.0f * LARGEST(hold[c]); } }
    else { EACH two[c] = tot[c]; }
  }
}

""" + handed + """

const uint mt = (start + own) / Words, nt = uint(NT0) + (start + own) % Words;
EACH {
  // Node 3 from its halves: once for the rounding of this sum, once as at the end of every node. Then the tree as in `servedLevels`.
  const float4 n3 = tot[c] + last_[(own * C + c) * 32u + lane];
  size[c] += extent_[(own * C + c) * 32u + lane] + 2.0f * LARGEST(n3);
  const float4 l = two[c] + n3;
  size[c] += 2.0f * LARGEST(l);
  hold[c] += l;
}
"""),
		]
	}

	/// From `b96c38af` (iwantaname21), edits of `productSource`. A turn of 64 columns has eight 16 x 16 x 16 products and 355 other instructions: 64
	/// integer conversions, some 60 steps to work out addresses, and decoding. This text reads a turn's rows, codes, scales and sums at fixed distances
	/// from four addresses that a lane works out once for a tile, and makes a code of its bits as an FP16 number. The products, their order, every sum
	/// and the bound are as they were. The fixed distances need the places of `nearLayout`. nil: another text than expected.
	private static func nearProduct(_ text: String, short: Bool, helped: Helped?) -> String? {
		let turns = helped?.turns ?? "uint i = 0; i < \(short ? "(few ? 1u : G / 4u)" : "G / 4u"); ++i"
		let from = #"""
const device bfloat* xl = xp + mt * G * 1024u + uint(a0_[1]) * 32u + uint(a0_[0]);
const device int8_t* cl = cs + nt * G * 2048u + uint(b0_[1]) * 32u + uint(b0_[0]);
const device bfloat* kl = co + nt * G * 64u + ni[0];
const device float* gl = gx + mt * G * 16u + mi[0];

"""#
		let first = helped == nil ? from : "", same = helped == nil ? "" : " && all(place == there[lane])"
		var edits: [(String, String)] = [
			(#"""
using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
"""#, #"""
auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
constexpr uint AV = 4u, BV = 8u;
// Rows and codes by hand, so that they can be read ahead of the products. A code less 128 as a half: the low bits of 1024 + (code), less 1152.
struct Half { ushort4 a[AV]; uint b[BV]; };
struct Coef { ushort4 s[2], b[2]; float gm[2]; };
#define TIMES(of) { \
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < AV; ++c) { const bfloat4 v_ = as_type<bfloat4>(of.a[c]); ca[uint16_t(4 * c)] = v_.x; ca[uint16_t(4 * c + 1)] = v_.y; ca[uint16_t(4 * c + 2)] = v_.z; ca[uint16_t(4 * c + 3)] = v_.w; } \
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
  op.run(ca, cb, d); }
"""#),
			(#"""
}
_Pragma("clang loop unroll(disable)")
"""#, #"""
}
struct Turn { Half h0, h1; Coef k; };
const auto a0_ = ca.get_multidimensional_index(uint16_t(0)), b0_ = cb.get_multidimensional_index(uint16_t(0));
\#(first)#define TAKE(to, g_) { const device bfloat* x_ = xl + int(g_) * 1024; const device int8_t* c_ = cl + int(g_) * 2048; const device bfloat* k_ = kl + int(g_) * 64; const device float* s_ = gl + int(g_) * 16; \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < 4; ++c) { const int at_ = (c & 1) * 256 + (c >> 1) * 16; to.h0.a[c] = *(const device ushort4*)(x_ + at_); to.h1.a[c] = *(const device ushort4*)(x_ + 512 + at_); } \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < 8; ++c) { const int at_ = (c & 1) * 256 + (c >> 2) * 16 + ((c >> 1) & 1) * 512; to.h0.b[c] = *(const device uint*)(c_ + at_); to.h1.b[c] = *(const device uint*)(c_ + 1024 + at_); } \
  _Pragma("clang loop unroll(full)") for (int h = 0; h < 2; ++h) { to.k.s[h] = *(const device ushort4*)(k_ + 16 * h); to.k.b[h] = *(const device ushort4*)(k_ + 32 + 16 * h); to.k.gm[h] = s_[8 * h]; } }
_Pragma("clang loop unroll(disable)")
"""#),
			(#"""
  for (\#(turns)) {
    const uint g = 4u * i + p, xb = mt * G + g, wb = nt * G + g;
    #define RUN(h) { \
      AT as(const_cast<device bfloat*>(xp) + xb * 1024u + (h) * 512u, extents<int32_t, 32, 16>()); \
      YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u, extents<int32_t, 32, 32>()); \
      op.run(as, ys, d); }
    RUN(0u)
    // Vector c of a lane: outputs c / 2, row c % 2 (checked below).
    float4 s[2], bp[2];
    float gm[2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
      const device bfloat* cf = co + wb * 64u + ni[2u * h];
      s[h] = float4(*(const device bfloat4*)cf);
      bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
      gm[h] = gx[xb * 16u + mi[h]];
    }
"""#, #"""
  for (\#(turns)) {
    const uint g = 4u * i + p; Turn t; TAKE(t, g)
    {
    TIMES(t.h0)
    float4 s[2], bp[2]; float gm[2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) { s[h] = float4(as_type<bfloat4>(t.k.s[h])); bp[h] = fma(s[h], 128.0f, float4(as_type<bfloat4>(t.k.b[h]))); gm[h] = t.k.gm[h]; }
"""#),
			(#"""
    RUN(1u)
"""#, #"""
    TIMES(t.h1)
"""#),
			(#"""
      size[c] = fma(LARGEST(tot[c]), 2.0f, size[c]);
"""#, #"""
      size[c] = fma(LARGEST(tot[c]), 2.0f, size[c]);
    }
"""#),
			(#"""
const uint4 place = uint4(mi[0], mi[1], mi[2], mi[3]) * 32u + uint4(ni[0], ni[1], ni[2], ni[3]);
bool alike = all((place & 3u) == 0u) && all((place & 4u) == (place.x & 4u)) && all(simd_shuffle_xor(place, ushort(1)) == (place ^ 4u))\#(same);
uint bits = 0u;      // a byte for each vector's eight outputs
EACH {
  alike = alike && ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u];
  _Pragma("clang loop unroll(full)")
  for (uint16_t j = 0; j < 4; ++j) {
    const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
    alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
  }
"""#, #"""
constexpr bool alike = true;
uint bits = 0u;      // a byte for each vector's eight outputs
EACH {
"""#),
			(#"""
if (!simd_all(alike)) {
"""#, #"""
if (!alike) {
"""#),
		]
		if helped != nil {
			// A helping SIMD group goes from tile to tile: the addresses stand in the loop over the nodes. The places need no comparison then.
			let loop = "  _Pragma(\"clang loop unroll(disable)\")\n  for (\(turns)) {\n"
			edits.append((loop, from + loop))
			edits.append(("if (!owner) there[lane] = uint4(mi[0], mi[1], mi[2], mi[3]) * 32u + uint4(ni[0], ni[1], ni[2], ni[3]);\n", ""))
			edits.append(("threadgroup uint4 there[32];\n", ""))
		}
		return Qwen4ExpWideWindows.edited(text, edits)
	}

	/// `nearProduct` with its rows where x has them (from submission 9fea0fb0, iwantaname21). A lane takes four neighbouring values at a time, so the copy
	/// in blocks of 32 columns brings it nothing: only the distances change. At 104 rows the last tile has eight rows more than x: its lanes read the
	/// eight above once more, and nothing of theirs is stored.
	private static func flatReads(_ text: String?) -> String? {
		text.flatMap { Qwen4ExpWideWindows.edited($0, [
			(" xp + mt * G * 1024u + uint(a0_[1]) * 32u + uint(a0_[0]);",
				" xp + (mt * 16u + uint(a0_[1])) * uint(K) + uint(a0_[0]); const int down_ = uint(W) % 16u == 0u || mt * 16u + 8u < uint(W) ? 8 * int(K) : 0;"),
			("x_ = xl + int(g_) * 1024;", "x_ = xl + int(g_) * 64;"),
			("const int at_ = (c & 1) * 256 + (c >> 1) * 16; to.h0.a[c]", "const int at_ = (c & 1) * down_ + (c >> 1) * 16; to.h0.a[c]"),
			("(x_ + 512 + at_); } \\\n", "(x_ + 32 + at_); } \\\n"),
		]) }
	}
	/// `rowsSource` without the copy.
	private static let flatRowsSource: String? = Qwen4ExpWideWindows.edited(rowsSource, [
		("*(device uint4*)(xp + (block * G + g) * uint(64 * R) + (o / 4u) * uint(32 * R) + t * 32u + (o % 4u) * 8u) = raw;\n", ""),
	])

	/// The same for one launch of a tile of 24 rows x 16 outputs: `wholeSource` here, and the shared gate's and up's product. The products,
	/// their order, every sum and the bound are as they were. The fixed distances need the places of `smallLayout`.
	static func smallByHand(_ text: String) -> String? { Qwen4ExpWideWindows.edited(text, smallEdits) }
	private static let smallEdits: [(String, String)] = [
		(#"""
using AT = tensor<device bfloat, extents<int32_t, 32, W>, tensor_inline>;
using YT = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();

"""#, #"""
// Operands of one's own come in 16 or 32 rows: here 32, the last eight zero.
constexpr auto near = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<near, execution_simdgroup> nop;
auto ca = nop.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = nop.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = nop.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
static_assert(W == 24, "the places below");
for (uint16_t c = 0; c < 4; ++c) { ca[uint16_t(20 + c)] = 0.0bf; ca[uint16_t(28 + c)] = 0.0bf; }
struct Half { ushort4 a[6]; uint b[4]; };
struct Turn { Half h0, h1; ushort4 s, b; float gm[3]; };
// A lane's rows: 0, 8 and 16 below its first one, columns 0 and 16 behind its first four. Its codes: outputs 0 and 8, the same columns. A code less 128
// as a half: the low bits of 1024 + (code), less 1152.
#define TIMES(of) { \
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < 6u; ++c) { const uint to_ = c == 5u ? 24u : 4u * c; const bfloat4 v_ = as_type<bfloat4>(of.a[c]); ca[uint16_t(to_)] = v_.x; ca[uint16_t(to_ + 1u)] = v_.y; ca[uint16_t(to_ + 2u)] = v_.z; ca[uint16_t(to_ + 3u)] = v_.w; } \
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < 4u; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
  nop.run(ca, cb, d); }

"""#),
		(#"""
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

"""#, #"""
const auto a0_ = ca.get_multidimensional_index(uint16_t(0)), b0_ = cb.get_multidimensional_index(uint16_t(0));
const device bfloat* xt = xp + uint(a0_[1]) * 32u + uint(a0_[0]);
const device int8_t* ct = cs + block * G * 2048u + (j0 + uint(b0_[1])) * 32u + uint(b0_[0]);
const device bfloat* kt = co + block * G * 64u + j0 + ni[0];
const device float* gt = gx + mi[0];
#define TAKE(to, g_) { const device bfloat* x_ = xt + int(g_) * (64 * W); const device int8_t* c_ = ct + int(g_) * 2048; const device bfloat* k_ = kt + int(g_) * 64; const device float* s_ = gt + int(g_) * W; \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < 6; ++c) { const int at_ = c < 4 ? (c & 1) * 256 + (c >> 1) * 16 : 512 + (c - 4) * 16; to.h0.a[c] = *(const device ushort4*)(x_ + at_); to.h1.a[c] = *(const device ushort4*)(x_ + 32 * W + at_); } \
  _Pragma("clang loop unroll(full)") for (int c = 0; c < 4; ++c) { const int at_ = (c & 1) * 256 + (c >> 1) * 16; to.h0.b[c] = *(const device uint*)(c_ + at_); to.h1.b[c] = *(const device uint*)(c_ + 1024 + at_); } \
  to.s = *(const device ushort4*)k_; to.b = *(const device ushort4*)(k_ + 32); \
  _Pragma("clang loop unroll(full)") for (int h = 0; h < 3; ++h) to.gm[h] = s_[8 * h]; }
_Pragma("clang loop unroll(disable)")
for (uint i = 0; i < G / 4u; ++i) {
  const uint g = 4u * i + p; Turn t; TAKE(t, g)
  TIMES(t.h0)
  const float4 one = float4(as_type<bfloat4>(t.s)), two = fma(one, 128.0f, float4(as_type<bfloat4>(t.b)));
  float4 s[C], bp[C];
  float gm[C];
  EACH { s[c] = one; bp[c] = two; gm[c] = t.gm[c]; }

"""#),
		(#"""
  RUN(1u)

"""#, #"""
  TIMES(t.h1)

"""#),
		(#"""
    // Both products must place their results alike and four outputs of a row together; if not, everything is open.
    bool alike = true;
    ALL for (uint16_t j = 0; j < 4; ++j) {
      const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
      alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
    }

"""#, ""),
		("(alike ? 0.0f : INFINITY) + ", ""),
	]
	/// The second pass of `wholeSource` from `261d9e02` (iwantaname21): the open outputs of a tile stand in a list, from prefix counts, and the four SIMD
	/// groups take them in turn. One chain, in the engine's plain order, with the codes as FP16 numbers: no test for odd values. The marks and every
	/// value are as they were. The steps' places are those of `FIXED`.
	private static func smallListed(_ text: String, share: Bool = shareSmall) -> String? { Qwen4ExpWideWindows.edited(text, listEdits + (share ? shareEdits : [])) }
	private static let shareEdits: [(String, String)] = [
		("threadgroup uint opened;\n", "threadgroup uint opened[3];\nstatic_assert(C == 3u, \"a SIMD group for each vector\");\nthreadgroup float4 own[2 * C * 32];\nif (p == 0u) EACH { own[c * 32u + lane] = tot[c]; own[(C + c) * 32u + lane] = run[c]; }\n"),
		("if (p == 0u) {\n  uint pending = 0u;\n  EACH {\n", "if (p < C) {\n  uint pending = 0u;\n  EACH if (c == p) {\n"),
		("l = tot[c] + NODE(value, 1u),", "l = own[c * 32u + lane] + NODE(value, 1u),"),
		("all = run[c] + NODE(size, 1u)", "all = own[(C + c) * 32u + lane] + NODE(size, 1u)"),
		("  uint start = simd_prefix", "  uint start = p * 128u + simd_prefix"),
		("  if (lane == 0u) opened = total;\n", "  if (lane == 0u) opened[p] = total;\n"),
		("const uint total = opened;\n", "const uint end0 = opened[0], end1 = end0 + opened[1], total = end1 + opened[2];\n"),
		("uint(list[turn])", "uint(list[turn < end0 ? turn : turn < end1 ? turn - end0 + 128u : turn - end1 + 256u])"),
	]
	private static let listEdits: [(String, String)] = [
		(#"""
threadgroup uint marked[Words];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p == 0u) {
  uint bits[Words];
  ALL for (uint j = 0; j < Words; ++j) bits[j] = 0u;
"""#, #"""
threadgroup ushort list[16 * W];
threadgroup uint opened;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p == 0u) {
  uint pending = 0u;
"""#),
		(#"""
    const uint at = uint(mi[c]) * 16u + ni[c], four = (bit.x | bit.y | bit.z | bit.w) << (at & 31u);
    ALL for (uint j = 0; j < Words; ++j) bits[j] |= j == (at >> 5u) ? four : 0u;
  }
  ALL for (uint j = 0; j < Words; ++j) {
    const uint all = simd_or(bits[j]);
    if (lane == j) marked[j] = all;
"""#, #"""
    pending |= (bit.x | bit.y | bit.z | bit.w) << (4u * c);
  }
  const uint count = popcount(pending);
  uint start = simd_prefix_exclusive_sum(count);
  const uint total = simd_sum(count);
  if (lane == 0u) opened = total;
  for (; pending != 0u; pending &= pending - 1u) {
    const uint j = ctz(pending), c = j >> 2u;
    list[start++] = ushort(uint(mi[c]) * 16u + ni[c] + (j & 3u));
"""#),
		(#"""
threadgroup_barrier(mem_flags::mem_threadgroup);
uint open[Words], turn = 0u, any_open = 0u;
ALL for (uint j = 0; j < Words; ++j) { open[j] = simd_broadcast_first(marked[j]); any_open |= open[j]; }
if (any_open == 0u) return;
threadgroup_barrier(mem_flags::mem_device);

"""#, "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"),
		(#"""
#if EVEN
// Lane n < 16 holds the open rows of output n. The open values, output after output, are cut into four equal runs, one a SIMD group,
// so that a group reads an output's codes for its rows in succession.
static_assert(W <= 32, "rows in a word");
uint few = 0u;
ALL for (uint j = 0; j < Words; ++j) {
  const uint o = lane < 16u ? open[j] >> lane : 0u;
  few |= ((o & 1u) | ((o >> 15u) & 2u)) << (2u * j);
}
const uint count = simd_sum(popcount(few)), from = p * count / 4u, upto = (p + 1u) * count / 4u;
uint n = 0u, rows = simd_shuffle(few, ushort(0));
_Pragma("clang loop unroll(disable)")
while (turn < upto) {
  while (rows == 0u && n < 15u) rows = simd_shuffle(few, ushort(++n));
  if (rows == 0u) return;
  const uint m = ctz(rows);
  rows &= rows - 1u;
  if (turn++ < from) continue;
#else
uint word = 0u;
_Pragma("clang loop unroll(disable)")
while (true) {
  while (open[word] == 0u && word + 1u < Words) ++word;
  if (open[word] == 0u) return;
  const uint at = word * 32u + ctz(open[word]), m = at >> 4u, n = at & 15u;
  open[word] &= open[word] - 1u;
  if ((turn++ & 3u) != p) continue;
#endif
  // a value outside 2^-93 ... 2^60: codes are then read as they are
  const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
"""#, #"""
const uint total = opened;
_Pragma("clang loop unroll(disable)")
for (uint turn = p; turn < total; turn += 4u) {
  const uint at = uint(list[turn]), m = at >> 4u, n = at & 15u;
"""#),
		(#"""
  const float4 c = float4(as_type<uchar4>(wv.x)), d = float4(as_type<uchar4>(wv.y)); \
  CHAIN(c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w) \
  sum += fma(s1[a], r, sm[i] * b1[a]);
  if (!odd) FORM(SMALL) else FORM(PLAIN)
"""#, #"""
  const uint2 ev = (wv & 0x00FF00FFu) | 0x64006400u, od = ((wv >> 8u) & 0x00FF00FFu) | 0x64006400u; \
  const half4 c02 = as_type<half4>(ev) - 1024.0h, c13 = as_type<half4>(od) - 1024.0h; \
  CHAIN(float(c02.x), float(c13.x), float(c02.y), float(c13.y), float(c02.z), float(c13.z), float(c02.w), float(c13.w)) \
  sum += fma(s1[a], r, sm[i] * b1[a]);
  FORM(PLAIN)
"""#),
	]
	private static let smallFits = smallByHand(wholeSource) != nil && smallLayout

	/// As `nearLayout`, for the 24-row tile, in a product of 32 rows (operands of one's own come in 16 or 32): rows 0, 8, 16 and 24 below a lane's
	/// first one, columns 0 and 16 behind its first four, outputs 0 and 8, and results of a row in fours, like the factor product's.
	/// And the units round to nearest there: the bound counts half a spacing for each loss.
	static let smallLayout: Bool = Qwen4ExpAccelQ8.checkNearest(32, 16, 32) && (try? withError { fault -> Bool in
		let probe = MLXFast.metalKernel(
			name: "qwen4_settled_small_layout", inputNames: ["marker"], outputNames: ["checked"], source: #"""
constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
using LT = tensor<device bfloat, extents<int32_t, 16, 24>, tensor_inline>;
using ZT = tensor<device bfloat, extents<int32_t, 16, 16>, tensor_inline>;
constexpr auto small = matmul2d_descriptor(24, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<small, execution_simdgroup> bop;
auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
// The shared gate and up have 32 factors.
using LW = tensor<device bfloat, extents<int32_t, 32, 24>, tensor_inline>;
using ZW = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
constexpr auto wide = matmul2d_descriptor(24, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<wide, execution_simdgroup> wop;
auto f = wop.template get_destination_cooperative_tensor<LW, ZW, float>();
const uint lane = thread_position_in_grid.x;
checked[lane] = 0u;
if (f.get_capacity() != e.get_capacity()) return;
if (lane != thread_index_in_simdgroup || ca.get_capacity() != 32 || cb.get_capacity() != 16 || d.get_capacity() != 16 || e.get_capacity() != 16) return;
const auto a = ca.get_multidimensional_index(uint16_t(0)), b = cb.get_multidimensional_index(uint16_t(0));
const auto v = d.get_multidimensional_index(uint16_t(0));
if ((uint(a[0]) | uint(b[0]) | uint(v[0])) & 3u) return;
if (uint(a[0]) > 12u || uint(b[0]) > 12u || uint(v[0]) > 12u || uint(a[1]) > 7u || uint(b[1]) > 7u || uint(v[1]) > 7u) return;
for (uint16_t j = 0; j < 32; ++j) {
  const auto x = ca.get_multidimensional_index(j);
  if (!ca.is_valid_element(j) || x[0] != a[0] + (j & 3) + 2 * (j & 8) || x[1] != a[1] + 2 * (j & 4) + (j & 16)) return;
  if (j >= 16) continue;
  const auto y = cb.get_multidimensional_index(j);
  if (!cb.is_valid_element(j) || y[0] != b[0] + (j & 3) + 2 * (j & 8) || y[1] != b[1] + 2 * (j & 4)) return;
  const auto o = d.get_multidimensional_index(j);
  if (!d.is_valid_element(j) || o[0] != v[0] + (j & 3) || o[1] != v[1] + 2 * (j & 12)) return;
  if (j >= 12) continue;
  // The factors' product has 24 rows.
  const auto r = e.get_multidimensional_index(j), q = f.get_multidimensional_index(j);
  if (!e.is_valid_element(j) || o[0] != r[0] || o[1] != r[1]) return;
  if (!f.is_valid_element(j) || o[0] != q[0] || o[1] != q[1]) return;
}
checked[lane] = marker[lane];
"""#, header: matrixHeader, ensureRowContiguous: true)
		let markers = (1 ... 32).map { UInt32($0) }
		let made = probe([MLXArray(markers)], template: [("T", DType.uint32)], grid: (32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[32]], outputDTypes: [.uint32])
		guard made.count == 1 else { return false }
		try checkedEval(made)
		try fault.check()
		return made[0].asArray(UInt32.self) == markers
	}) ?? false

	/// Whether the products of this form have that text, and the units place their operands and results as it assumes.
	private static func nearFits(_ shape: Shape, _ form: Form) -> Bool {
		let helped = form.helped.flatMap { Helped.forms[$0] }
		return [false, true].allSatisfy { short in
			nearProduct(productSource(form.local != nil, short: short, helped: helped), short: short, helped: helped) != nil
				&& (!form.nodes || nearProduct(productSource(true, short: short), short: short, helped: nil) != nil)
		} && nearLayout(shape.factors)
	}

	/// For a product with its sums in registers, one or two tiles a threadgroup (`Qwen4ExpSettledDown`, `fixedKeys`).
	static func supportsRegisterReads(_ shape: Shape) -> Bool { nearFits(shape, Form(local: 1, near: true)) }

	/// `nearProduct` with fewer instructions a turn, by name: codes as FP16 numbers by integer conversions where those are fewer steps than their bits, sums in
	/// registers, the reads of the factors' product issued together. Every product, every sum and its order, and the bound are as they were.
	private static let leanTexts: [String: [(String, String)]] = [
		"regHalf": [
			(#"""
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
"""#, #"""
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; const half2 a_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); const uint o_ = v_ >> 8u; const half4 e_ = half4(a_.x, half(as_type<char4>(o_).x), a_.y, half(as_type<char4>(o_).z)); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = e_.y; cb[uint16_t(4 * c + 2)] = e_.z; cb[uint16_t(4 * c + 3)] = e_.w; } \
"""#),
			(#"""
threadgroup float4 hold_[2 * C * 32 * TILES]; threadgroup float4* hold = hold_ + own * (2u * C * 32u) + lane;
"""#, #"""
float4 ev[C], first[C];
"""#),
			(#"""
    EACH hold[(p / 2u * C + c) * 32u] = tot[c];
  } else {
    EACH {
      const float4 l = hold[(p / 2u * C + c) * 32u] + tot[c];
      size[c] += 2.0f * LARGEST(l);      // this level of the tree, in both orders
      if (p == 1u) hold[c * 32u] = l; else hold[c * 32u] += l;
"""#, #"""
    EACH ev[c] = tot[c];
  } else {
    EACH {
      const float4 l = ev[c] + tot[c];
      size[c] += 2.0f * LARGEST(l);      // this level of the tree, in both orders
      if (p == 1u) first[c] = l; else first[c] += l;
"""#),
			(#"""
  const float4 v = hold[c * 32u];
"""#, #"""
  const float4 v = first[c];
"""#),
		],
		"boundHalf": [
			(#"""
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
"""#, #"""
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; const half2 a_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); const uint o_ = v_ >> 8u; const half4 e_ = half4(a_.x, half(as_type<char4>(o_).x), a_.y, half(as_type<char4>(o_).z)); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = e_.y; cb[uint16_t(4 * c + 2)] = e_.z; cb[uint16_t(4 * c + 3)] = e_.w; } \
"""#),
			(#"""
using LT = tensor<device bfloat, extents<int32_t, Factors, 16>, tensor_inline>;
using ZT = tensor<device bfloat, extents<int32_t, Factors, 32>, tensor_inline>;
LT l0(const_cast<device bfloat*>(lim) + mt * uint(16 * Factors), extents<int32_t, Factors, 16>());
ZT z0(const_cast<device bfloat*>(caps) + nt * uint(32 * Factors), extents<int32_t, Factors, 32>());
constexpr auto small = matmul2d_descriptor(16, 32, Factors, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<small, execution_simdgroup> bop;
auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
bop.run(l0, z0, e);
"""#, #"""
#define PUT(to, of, N_) _Pragma("clang loop unroll(full)") for (int c = 0; c < N_; ++c) { const bfloat4 v_ = as_type<bfloat4>(of[c]); to[uint16_t(4 * c)] = v_.x; to[uint16_t(4 * c + 1)] = v_.y; to[uint16_t(4 * c + 2)] = v_.z; to[uint16_t(4 * c + 3)] = v_.w; }
constexpr auto small = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply), more_ = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<small, execution_simdgroup> bop; matmul2d<more_, execution_simdgroup> bop2;
auto fa = bop.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(); auto fb = bop.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto e = bop.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(fa)>, metal::remove_addrspace_t<decltype(fb)>, float>();
{
  static_assert(Factors == 128, "row and column factors");
  const device bfloat* pa = lim + (mt * 16u + uint(a0_[1])) * uint(Factors) + uint(a0_[0]);
  const device bfloat* pb = caps + (nt * 32u + uint(b0_[1])) * uint(Factors) + uint(b0_[0]);
  { ushort4 A_[4][4], B_[4][8];
    _Pragma("clang loop unroll(full)") for (int f = 0; f < 4; ++f) { const device bfloat* qa = pa + 0 + f * 32; const device bfloat* qb = pb + 0 + f * 32;
      _Pragma("clang loop unroll(full)") for (int c = 0; c < 4; ++c) A_[f][c] = *(const device ushort4*)(qa + (c & 1) * 8 * Factors + (c >> 1) * 16);
      _Pragma("clang loop unroll(full)") for (int c = 0; c < 8; ++c) B_[f][c] = *(const device ushort4*)(qb + (c & 1) * 8 * Factors + ((c >> 1) & 1) * 16 * Factors + (c >> 2) * 16); }
    PUT(fa, A_[0], 4) PUT(fb, B_[0], 8) bop.run(fa, fb, e);
    PUT(fa, A_[1], 4) PUT(fb, B_[1], 8) bop2.run(fa, fb, e);
    PUT(fa, A_[2], 4) PUT(fb, B_[2], 8) bop2.run(fa, fb, e);
    PUT(fa, A_[3], 4) PUT(fb, B_[3], 8) bop2.run(fa, fb, e);
  }
}
"""#),
		],
		"regHalfRegisters": [
			(#"""
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; \
    const half2 e_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h), o_ = as_type<half2>(((v_ >> 8u) & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = o_.x; cb[uint16_t(4 * c + 2)] = e_.y; cb[uint16_t(4 * c + 3)] = o_.y; } \
"""#, #"""
  _Pragma("clang loop unroll(full)") for (uint c = 0; c < BV; ++c) { const uint v_ = of.b[c]; const half2 a_ = as_type<half2>((v_ & 0x00ff00ffu) ^ 0x64806480u) - half2(1152.0h); const uint o_ = v_ >> 8u; const half4 e_ = half4(a_.x, half(as_type<char4>(o_).x), a_.y, half(as_type<char4>(o_).z)); \
    cb[uint16_t(4 * c)] = e_.x; cb[uint16_t(4 * c + 1)] = e_.y; cb[uint16_t(4 * c + 2)] = e_.z; cb[uint16_t(4 * c + 3)] = e_.w; } \
"""#),
		],
	]
	private static let noText = "#error another text\n"

	/// `boundHalf` fills the operands of the bounds' product itself, at the places of the first product's. Every element of both, of the sum and of the
	/// form that adds to it has to stand where the first product has it: a factor elsewhere would make some bounds too small, which no output shows.
	private static func boundLayout() -> Bool {
		(try? withError { fault -> Bool in
			let probe = MLXFast.metalKernel(
				name: "qwen4_settled_bound_layout", inputNames: ["marker"], outputNames: ["checked"], source: #"""
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto more = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op, bop;
matmul2d<more, execution_simdgroup> bop2;
auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
auto fa = bop.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto fb = bop.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto e = bop.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(fa)>, metal::remove_addrspace_t<decltype(fb)>, float>();
auto ga = bop2.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto gb = bop2.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto g = bop2.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ga)>, metal::remove_addrspace_t<decltype(gb)>, float>();
const uint lane = thread_position_in_grid.x;
checked[lane] = 0u;
if (ca.get_capacity() != 16 || fa.get_capacity() != 16 || ga.get_capacity() != 16 || cb.get_capacity() != 32 || fb.get_capacity() != 32 ||
    gb.get_capacity() != 32 || d.get_capacity() != 16 || e.get_capacity() != 16 || g.get_capacity() != 16) return;
#define SAME(p, q) (q.is_valid_element(j) && all(uint2(p.get_multidimensional_index(j)[0], p.get_multidimensional_index(j)[1]) == \
    uint2(q.get_multidimensional_index(j)[0], q.get_multidimensional_index(j)[1])))
for (uint16_t j = 0; j < 32; ++j) {
  if (!cb.is_valid_element(j) || !SAME(cb, fb) || !SAME(cb, gb)) return;
  if (j >= 16) continue;
  if (!ca.is_valid_element(j) || !SAME(ca, fa) || !SAME(ca, ga) || !d.is_valid_element(j) || !SAME(d, e) || !SAME(d, g)) return;
}
checked[lane] = marker[lane];
"""#, header: matrixHeader, ensureRowContiguous: true)
			let markers = (1 ... 32).map { UInt32($0) }
			let made = probe([MLXArray(markers)], grid: (32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[32]], outputDTypes: [.uint32])
			guard made.count == 1 else { return false }
			try checkedEval(made)
			try fault.check()
			return made[0].asArray(UInt32.self) == markers
		}) ?? false
	}


	/// The fixed distances in TAKE require a particular order of the left, right and result fragments.
	/// Check every element before the first such read, including the factor product and the two lanes per mask byte.
	static func nearLayout(_ factors: Int) -> Bool {
		(try? withError { fault -> Bool in
			let probe = MLXFast.metalKernel(
				name: "qwen4_settled_near_layout", inputNames: ["marker"], outputNames: ["checked"], source: #"""
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto d = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
using LT = tensor<device bfloat, extents<int32_t, F, 16>, tensor_inline>;
using ZT = tensor<device bfloat, extents<int32_t, F, 32>, tensor_inline>;
constexpr auto small = matmul2d_descriptor(16, 32, F, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<small, execution_simdgroup> bop;
auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
const uint lane = thread_position_in_grid.x;
checked[lane] = 0u;
if (ca.get_capacity() != 16 || cb.get_capacity() != 32 || d.get_capacity() != 16 || e.get_capacity() != 16) return;
const auto a = ca.get_multidimensional_index(uint16_t(0)), b = cb.get_multidimensional_index(uint16_t(0));
const auto v = d.get_multidimensional_index(uint16_t(0));
const uint place = uint(v[1]) * 32u + uint(v[0]);
const uint next = simd_shuffle_xor(place, ushort(1));
if (lane != thread_index_in_simdgroup || next != (place ^ 4u)) return;
if ((uint(a[0]) | uint(b[0]) | uint(v[0])) & 3u) return;
if (uint(a[0]) > 12u || uint(b[0]) > 12u || uint(v[0]) > 12u ||
    uint(a[1]) > 7u || uint(b[1]) > 7u || uint(v[1]) > 7u) return;
for (uint16_t j = 0; j < 32; ++j) {
  const auto y = cb.get_multidimensional_index(j);
  if (!cb.is_valid_element(j) || y[0] != b[0] + (j & 3) + (j & 16) || y[1] != b[1] + 2 * (j & 12)) return;
  if (j >= 16) continue;
  const auto x = ca.get_multidimensional_index(j);
  if (!ca.is_valid_element(j) || x[0] != a[0] + (j & 3) + 2 * (j & 8) || x[1] != a[1] + 2 * (j & 4)) return;
  const auto o = d.get_multidimensional_index(j), r = e.get_multidimensional_index(j);
  if (!d.is_valid_element(j) || !e.is_valid_element(j) || o[0] != r[0] || o[1] != r[1] ||
      o[0] != v[0] + (j & 3) + 2 * (j & 8) || o[1] != v[1] + 2 * (j & 4)) return;
}
checked[lane] = marker[lane];
"""#, header: matrixHeader, ensureRowContiguous: true)
			let markers = (1 ... 32).map { UInt32($0) }
			let made = probe([MLXArray(markers)], template: [("F", factors)], grid: (32, 1, 1), threadGroup: (32, 1, 1),
				outputShapes: [[32]], outputDTypes: [.uint32])
			guard made.count == 1 else { return false }
			try checkedEval(made)
			try fault.check()
			return made[0].asArray(UInt32.self) == markers
		}) ?? false
	}

	/// A SIMD group forms a tile of 16 rows x 32 outputs. The TILES tiles of a threadgroup lie below each other, so they read the same codes at
	/// about the same time.
	/// Group g of 64 columns goes into its node's sum in three fused steps: s d1, s d2, (b + 128 s) sum x, with d1 and d2 the matrix
	/// units' dots of 32 columns. The sum is measured after the first step and twice after the last: the second one's result is that less the
	/// third's term, which the row factors have.
	/// The last factor of D covers the FP32 roundings of the bound itself and the terms of second order, together below 2^-15 of it.
	private static func productSource(_ local: Bool, short: Bool = false, helped: Helped? = nil) -> String { """
const uint lane = thread_index_in_simdgroup, own = simdgroup_index_in_threadgroup;
\(short ? Qwen4ExpWarmCode.few : "")
\(helped?.places ?? servedTiles)
constexpr uint C = 4u, G = uint(K / 64);      // a lane holds C vectors of four outputs
constexpr int Factors = K / 16 / JOIN;
constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
using AT = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;
using YT = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
#define EACH _Pragma("clang loop unroll(full)") for (uint c = 0; c < C; ++c)
#define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
ushort ni[C], mi[C];
float size[C];      // sizes of the running sums, added up: the largest of a vector's four each time
// Finished nodes wait in threadgroup memory, or in registers (`local`).
\(helped?.nodes ?? (local ? "float4 ev[C], first[C];" : "threadgroup float4 hold_[2 * C * 32 * TILES]; threadgroup float4* hold = hold_ + own * (2u * C * 32u) + lane;"))
EACH {
  const auto at = d.get_multidimensional_index(uint16_t(4 * c));
  ni[c] = ushort(at[0]);
  mi[c] = ushort(at[1]);
  size[c] = 0.0f;
}
_Pragma("clang loop unroll(disable)")
\(helped?.node ?? "for (uint p = 0; p < 4u; ++p) {\n  float4 tot[C];\n  EACH tot[c] = 0.0f;")
  _Pragma("clang loop unroll(disable)")
  for (\(helped?.turns ?? "uint i = 0; i < \(short ? "(few ? 1u : G / 4u)" : "G / 4u"); ++i")) {
    const uint g = 4u * i + p, xb = mt * G + g, wb = nt * G + g;
    #define RUN(h) { \\
      AT as(const_cast<device bfloat*>(xp) + xb * 1024u + (h) * 512u, extents<int32_t, 32, 16>()); \\
      YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u, extents<int32_t, 32, 32>()); \\
      op.run(as, ys, d); }
    RUN(0u)
    // Vector c of a lane: outputs c / 2, row c % 2 (checked below).
    float4 s[2], bp[2];
    float gm[2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
      const device bfloat* cf = co + wb * 64u + ni[2u * h];
      s[h] = float4(*(const device bfloat4*)cf);
      bp[h] = fma(s[h], 128.0f, float4(*(const device bfloat4*)(cf + 32)));
      gm[h] = gx[xb * 16u + mi[h]];
    }
    EACH {
      tot[c] = fma(FOUR(d), s[c >> 1u], tot[c]);
      size[c] += LARGEST(tot[c]);
    }
    RUN(1u)
    EACH {
      tot[c] = fma(gm[c & 1u], bp[c >> 1u], fma(FOUR(d), s[c >> 1u], tot[c]));
      size[c] = fma(LARGEST(tot[c]), 2.0f, size[c]);
    }
  }
\(helped?.levels ?? servedLevels(local))
// row factors x column factors
using LT = tensor<device bfloat, extents<int32_t, Factors, 16>, tensor_inline>;
using ZT = tensor<device bfloat, extents<int32_t, Factors, 32>, tensor_inline>;
LT l0(const_cast<device bfloat*>(lim) + mt * uint(16 * Factors), extents<int32_t, Factors, 16>());
ZT z0(const_cast<device bfloat*>(caps) + nt * uint(32 * Factors), extents<int32_t, Factors, 32>());
constexpr auto small = matmul2d_descriptor(16, 32, Factors, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<small, execution_simdgroup> bop;
auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
bop.run(l0, z0, e);
// Both products must place their results alike, and as assumed above and below: four outputs of a row together, the next or the last four
// of the same eight in the neighbouring lane. If not, everything is open.
const uint4 place = uint4(mi[0], mi[1], mi[2], mi[3]) * 32u + uint4(ni[0], ni[1], ni[2], ni[3]);
bool alike = all((place & 3u) == 0u) && all((place & 4u) == (place.x & 4u)) && all(simd_shuffle_xor(place, ushort(1)) == (place ^ 4u))\(helped == nil ? "" : " && all(place == there[lane])");
uint bits = 0u;      // a byte for each vector's eight outputs
EACH {
  alike = alike && ni[c] == ni[c & 2u] && mi[c] == mi[c & 1u];
  _Pragma("clang loop unroll(full)")
  for (uint16_t j = 0; j < 4; ++j) {
    const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
    alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
  }
  \(helped != nil ? "const float4 v = hold[c];" : local ? "const float4 v = first[c];" : "const float4 v = hold[c * 32u];")
  const uint row = mt * 16u + mi[c], n0 = nt * 32u + ni[c];
  const float4 D = (size[c] + FOUR(e) + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
  const bool4 bounded = D > 0x1p-100f && D < INFINITY;
  const bfloat4 lo = bfloat4(v - D), hi = bfloat4(v + D);
  bool4 same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && bounded;
  #if ABSORB
  // The lower end stays where the residual absorbs the rest.
  const uint in = min(row, uint(W) - 1u);
  if (!all(same)) same = same || (bounded && absorbed(lo, hi, hyper + in * uint(4 * N) + n0, inject + in * 4u));
  if (row < uint(W)) *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = lo;
  #elif GATES
  // The query's outputs, then the gates. The lower end stays where the sigmoid does not tell them apart.
  if (n0 >= uint(N / 2) && !all(same)) same = gate_absorbed(lo, hi, same, bounded);
  if (row < uint(W)) *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = lo;
  #elif ENDS
  // Ends without a bound may be finite all the same. As NaN no reader takes them for ends.
  const bfloat4 low = select(bfloat4(bfloat(NAN)), lo, bounded), top = select(bfloat4(bfloat(NAN)), hi, bounded);
  if (row < uint(W)) {
    *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = low;
    if (!all(same)) *(device bfloat4*)(high + row * uint(N) + n0) = top;
  }
  #else
  if (row < uint(W)) *(device bfloat4*)(y + row * uint(NY) + n0 - uint(NT0) * 32u) = bfloat4(v);
  #endif
  const uint4 bit = select(uint4(1u, 2u, 4u, 8u), uint4(0u), same);
  bits |= (bit.x | bit.y | bit.z | bit.w) << (8u * c + (ni[c] & 4u));
}
bits |= simd_shuffle_xor(bits, ushort(1));
if (!simd_all(alike)) {
  #if ENDS
  // No end is known.
  simdgroup_barrier(mem_flags::mem_device);
  for (uint t = mt * 16u; t < min(mt * 16u + 16u, uint(W)); ++t) y[t * uint(N) + nt * 32u + lane] = bfloat(NAN);
  #endif
  if (lane < 16u && mt * 16u + lane < uint(W)) opened[(mt * 16u + lane) * uint(NY / 32) + nt - uint(NT0)] = ~0u;
} else if ((ni[0] & 4u) == 0u) {
  EACH {
    const uint row = mt * 16u + mi[c];
    if (row < uint(W)) ((device uchar*)opened)[(row * uint(NY / 32) + nt - uint(NT0)) * 4u + (ni[c] >> 3u)] = uchar(bits >> (8u * c));
  }
}
"""
	}

	/// An octet of the engine: eight fused steps from the first column on, then the scale, and the bias times the octet sum.
	private static let octetSteps = """

#define CHAIN(c0, c1, c2, c3, c4, c5, c6, c7) \\
  float r = e.x * c0; r = fma(e.y, c1, r); r = fma(e.z, c2, r); r = fma(e.w, c3, r); \\
  r = fma(f.x, c4, r); r = fma(f.y, c5, r); r = fma(f.z, c6, r); r = fma(f.w, c7, r);
// A code byte as the low bits of a half is c 2^-24, exact, and the scale takes the 2^24 back.
#define SMALL \\
  const uint2 ev = wv & 0x00FF00FFu, od = (wv >> 8u) & 0x00FF00FFu; \\
  const half2 h0 = as_type<half2>(ev.x), h1 = as_type<half2>(od.x), h2 = as_type<half2>(ev.y), h3 = as_type<half2>(od.y); \\
  CHAIN(float(h0.x), float(h1.x), float(h0.y), float(h1.y), float(h2.x), float(h3.x), float(h2.y), float(h3.y)) \\
  sum += fma(s1[a] * 0x1p24f, r, sm[i] * b1[a]);
#define PLAIN \\
  const float4 c = float4(as_type<uchar4>(wv.x)), d = float4(as_type<uchar4>(wv.y)); \\
  CHAIN(c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w) \\
  sum += fma(s1[a], r, sm[i] * b1[a]);

"""

	/// The same for all W rows x 16 outputs in a threadgroup, a SIMD group for each node of the tree, and then its open outputs again, shared
	/// by the four. Outputs are written in the checkpoint's order. For few rows: a pass of its own would read half the weights a second time.
	private static let wholeSource = """
const uint lane = thread_index_in_simdgroup, p = simdgroup_index_in_threadgroup, nt = uint(NT0) + threadgroup_position_in_grid.y;
constexpr uint C = uint(W) / 8u, G = uint(K / 64), P = uint(K / 256), Words = uint(W) / 2u;
const uint block = nt >> 1u, j0 = (nt & 1u) * 16u, first = COLUMN(nt * 16u);
constexpr int Factors = K / 16 / JOIN;
static_assert(Factors % 16 == 0, "factors");
constexpr auto desc = matmul2d_descriptor(W, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
using AT = tensor<device bfloat, extents<int32_t, 32, W>, tensor_inline>;
using YT = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;
auto d = op.template get_destination_cooperative_tensor<AT, YT, float>();
#define FOUR(from) float4(from[uint16_t(4 * c)], from[uint16_t(4 * c + 1)], from[uint16_t(4 * c + 2)], from[uint16_t(4 * c + 3)])
#define ALL _Pragma("clang loop unroll(full)")
#define EACH ALL for (uint c = 0; c < C; ++c)
#define LARGEST(v) max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)))
ushort ni[C], mi[C];
float4 run[C], tot[C];      // sizes of the running sums, and the node's value
float most[C];      // sizes of its running sums: the largest of a vector's four each time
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
  #define RUN(h) { \\
    AT as(const_cast<device bfloat*>(xp) + g * uint(64 * W) + (h) * uint(32 * W), extents<int32_t, 32, W>()); \\
    YT ys(const_cast<device int8_t*>(cs) + wb * 2048u + (h) * 1024u + j0 * 32u, extents<int32_t, 32, 16>()); \\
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
  EACH {
    tot[c] = fma(FOUR(d), s[c], tot[c]);
    most[c] += LARGEST(tot[c]);
  }
  RUN(1u)
  EACH {
    tot[c] = fma(gm[c], bp[c], fma(FOUR(d), s[c], tot[c]));
    most[c] = fma(LARGEST(tot[c]), 2.0f, most[c]);
  }
}
{
  // row factors x column factors, 16 of them a SIMD group: the sizes of all four are added below
  using LT = tensor<device bfloat, extents<int32_t, 16, W>, tensor_inline>;
  using ZT = tensor<device bfloat, extents<int32_t, 16, 16>, tensor_inline>;
  constexpr auto small = matmul2d_descriptor(W, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<small, execution_simdgroup> bop;
  auto e = bop.template get_destination_cooperative_tensor<LT, ZT, float>();
  EACH {
    // Both products must place their results alike and four outputs of a row together; if not, everything is open.
    bool alike = true;
    ALL for (uint16_t j = 0; j < 4; ++j) {
      const auto to = e.get_multidimensional_index(uint16_t(4 * c + j)), at = d.get_multidimensional_index(uint16_t(4 * c + j));
      alike = alike && uint(to[0]) == ni[c] + j && uint(to[1]) == mi[c] && uint(at[0]) == ni[c] + j && uint(at[1]) == mi[c];
    }
    run[c] = most[c] + (alike ? 0.0f : INFINITY) + fabs(tot[c]);
  }
  ALL for (uint q = 0; q < uint(Factors + 63) / 64u; ++q) {
    const uint from = (4u * q + p) * 16u;
    if (from < uint(Factors)) {
      LT l0(const_cast<device bfloat*>(lim) + from, extents<int32_t, 16, W>(), array<int32_t, 2>{1, Factors});
      ZT z0(const_cast<device bfloat*>(caps) + nt * uint(16 * Factors) + from, extents<int32_t, 16, 16>(), array<int32_t, 2>{1, Factors});
      bop.run(l0, z0, e);
      EACH run[c] += FOUR(e);
    }
  }
}
// The first SIMD group adds the nodes as the engine does and marks the open outputs: bit 16 m + n of the tile.
#if EVEN
// It keeps its own node in registers. A size is stored as the next bf16 above it, so that the bound only grows.
threadgroup float4 value[3 * C * 32];
threadgroup bfloat4 size[3 * C * 32];
if (p != 0u) EACH {
  value[((p - 1u) * C + c) * 32u + lane] = tot[c];
  size[((p - 1u) * C + c) * 32u + lane] = as_type<bfloat4>(ushort4((as_type<uint4>(run[c]) + 0xffffu) >> 16u));
}
#define NODE(of, q) float4(of[((q - 1u) * C + c) * 32u + lane])
#else
threadgroup float4 value[4 * C * 32], size[4 * C * 32];
EACH {
  value[(p * C + c) * 32u + lane] = tot[c];
  size[(p * C + c) * 32u + lane] = run[c];
}
#define NODE(of, q) of[((q) * C + c) * 32u + lane]
#endif
threadgroup uint marked[Words];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p == 0u) {
  uint bits[Words];
  ALL for (uint j = 0; j < Words; ++j) bits[j] = 0u;
  EACH {
    const float4 l = tot[c] + NODE(value, 1u), h = NODE(value, 2u) + NODE(value, 3u), v = l + h;
    const float4 all = run[c] + NODE(size, 1u) + NODE(size, 2u) + NODE(size, 3u) + 2.0f * (fabs(l) + fabs(h));
    const float4 D = (all + 3.0f * fabs(v)) * (0x1p-24f * (1.0f + 0x1p-10f));
    #if ABSORB || GATES
    const bfloat4 lo = bfloat4(v - D), hi = bfloat4(v + D);
    const bool4 bounded = D > 0x1p-100f && D < INFINITY;
    bool4 same = as_type<ushort4>(lo) == as_type<ushort4>(hi) && bounded;
    #if GATES
    if (nt * 16u >= uint(N / 2) && !metal::all(same)) same = gate_absorbed(lo, hi, same, bounded);
    #else
    if (!metal::all(same)) same = same || (bounded && absorbed(lo, hi, hyper + uint(mi[c]) * uint(4 * N) + first + ni[c], inject + uint(mi[c]) * 4u));
    #endif
    *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = lo;
    #else
    *(device bfloat4*)(y + uint(mi[c]) * uint(N) + first + ni[c]) = bfloat4(v);
    const bool4 same = (as_type<ushort4>(bfloat4(v - D)) == as_type<ushort4>(bfloat4(v + D))) && D > 0x1p-100f && D < INFINITY;
    #endif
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
uint open[Words], turn = 0u, any_open = 0u;
ALL for (uint j = 0; j < Words; ++j) { open[j] = simd_broadcast_first(marked[j]); any_open |= open[j]; }
if (any_open == 0u) return;
threadgroup_barrier(mem_flags::mem_device);
const uint half_block = ((lane >> 2u) & 1u) * 32u, column = (lane & 3u) * 8u;
#if FIXED
// Where this lane's codes, values, scales and sums of row 0 and output 0 begin; its steps lie at fixed distances from there.
const uint wb0 = block * G + (lane >> 3u);
const device int8_t* cl = cs + (wb0 * 64u + half_block + j0) * 32u + column;
const device bfloat* xl = xp + ((lane >> 3u) * uint(2 * W) + (half_block >> 5u) * uint(W)) * 32u + column;
const device bfloat* kl = co + wb0 * 64u + j0;
const device float* sl = sp + lane;
#endif
#if EVEN
// Lane n < 16 holds the open rows of output n. The open values, output after output, are cut into four equal runs, one a SIMD group,
// so that a group reads an output's codes for its rows in succession.
static_assert(W <= 32, "rows in a word");
uint few = 0u;
ALL for (uint j = 0; j < Words; ++j) {
  const uint o = lane < 16u ? open[j] >> lane : 0u;
  few |= ((o & 1u) | ((o >> 15u) & 2u)) << (2u * j);
}
const uint count = simd_sum(popcount(few)), from = p * count / 4u, upto = (p + 1u) * count / 4u;
uint n = 0u, rows = simd_shuffle(few, ushort(0));
_Pragma("clang loop unroll(disable)")
while (turn < upto) {
  while (rows == 0u && n < 15u) rows = simd_shuffle(few, ushort(++n));
  if (rows == 0u) return;
  const uint m = ctz(rows);
  rows &= rows - 1u;
  if (turn++ < from) continue;
#else
uint word = 0u;
_Pragma("clang loop unroll(disable)")
while (true) {
  while (open[word] == 0u && word + 1u < Words) ++word;
  if (open[word] == 0u) return;
  const uint at = word * 32u + ctz(open[word]), m = at >> 4u, n = at & 15u;
  open[word] &= open[word] - 1u;
  if ((turn++ & 3u) != p) continue;
#endif
  // a value outside 2^-93 ... 2^60: codes are then read as they are
  const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
  float sum = 0.0f;
  // Eight steps of a lane at a time, or the two of 512 columns.
  constexpr uint Steps = P < 8u ? P : 8u;
  ALL for (uint from = 0; from < P; from += Steps) {
  uint2 ww[Steps];
  uint4 xw[Steps];
  float s1[Steps], b1[Steps], sm[Steps];
#if FIXED
  const device int8_t* cn = cl + n * 32u;
  const device bfloat* xn = xl + m * 32u;
  const device bfloat* kn = kl + n;
  const device float* sn = sl + m * uint(K / 8);
  ALL for (int i = 0; i < int(Steps); ++i) {
    const int step = int(from) + i;
    ww[i] = *(const device uint2*)(cn + step * 8192) ^ 0x80808080u;
    xw[i] = *(const device uint4*)(xn + step * (256 * W));
    s1[i] = float(kn[step * 256]);
    b1[i] = float(kn[step * 256 + 32]);
    sm[i] = sn[step * 32];
  }
#else
  ALL for (uint i = 0; i < Steps; ++i) {
    const uint step = from + i, g = 4u * step + (lane >> 3u), wb = block * G + g;
    ww[i] = *(const device uint2*)(cs + (wb * 64u + half_block + j0 + n) * 32u + column) ^ 0x80808080u;
    xw[i] = *(const device uint4*)(xp + (g * uint(2 * W) + (half_block >> 5u) * uint(W) + m) * 32u + column);
    s1[i] = float(co[wb * 64u + j0 + n]);
    b1[i] = float(co[wb * 64u + 32u + j0 + n]);
    sm[i] = sp[m * uint(K / 8) + step * 32u + lane];
  }
#endif
  #define FORM(STEP) ALL for (uint i = 0; i < Steps; ++i) { \\
    const uint a = i; \\
    const uint2 wv = ww[i]; \\
    const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
    STEP }
""" + octetSteps + """
  if (!odd) FORM(SMALL) else FORM(PLAIN)
  }
  ALL for (ushort j = 1; j < 32; j *= 2) sum += simd_shuffle_xor(sum, j);
  if (lane == 0u) y[m * uint(N) + first + n] = bfloat(sum);
}
"""

	/// A SIMD group takes one row and 64 outputs: settled ones are copied, open ones formed in the engine's order. Scales and biases come
	/// from the checkpoint's own arrays, where an output's values lie together. The pass covers WORDS x 32 outputs from FIRST x 32 on.
	private static let againSource = """
const uint lane = thread_index_in_simdgroup, m = thread_position_in_grid.y, slice = thread_position_in_grid.x >> 5u;
constexpr uint Mine = 2u, P = uint(K / 256), Wide = uint(WORDS) * 32u, From = uint(FIRST) * 32u;
uint mark[Mine], any_open = 0u;
_Pragma("clang loop unroll(full)")
for (uint i = 0; i < Mine; ++i) {
  const uint word = slice * Mine + i, at = word * 32u + lane;
  mark[i] = open[m * uint(NY / 32) + uint(FIRST - NT0) + word];
  any_open |= mark[i];
  if (((mark[i] >> lane) & 1u) == 0u) y[m * Wide + at] = y1[m * uint(NY) + From - uint(NT0) * 32u + at];
}
if (any_open == 0u) return;
// a value outside 2^-93 ... 2^60: codes are then read as they are
const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
uint4 xw[P];
float sm[P];
_Pragma("clang loop unroll(full)")
for (uint i = 0; i < P; ++i) {
  xw[i] = *(const device uint4*)(x + m * uint(K) + i * 256u + 8u * lane);
  sm[i] = sp[m * uint(K / 8) + i * 32u + lane];
}
// One output: 32 lanes, K / 256 fused octets each, then the lanes in pairs. Eight steps of codes and coefficients are read ahead.
#define FORM(STEP) { \\
  float sum = 0.0f; \\
  const uint from = COLUMN(From + n), at = from * uint(K / 64) + (lane >> 3u); \\
  _Pragma("clang loop unroll(full)") \\
  for (uint i0 = 0; i0 < P; i0 += 8u) { \\
    uint2 ww[8]; \\
    float s1[8], b1[8]; \\
    _Pragma("clang loop unroll(full)") \\
    for (uint a = 0; a < 8u; ++a) { \\
      const uint i = i0 + a; \\
      ww[a] = *(const device uint2*)((const device uchar*)codes + from * uint(K) + i * 256u + 8u * lane); \\
      s1[a] = float(sc[at + 4u * i]); \\
      b1[a] = float(bi[at + 4u * i]); \\
    } \\
    _Pragma("clang loop unroll(full)") \\
    for (uint a = 0; a < 8u; ++a) { \\
      const uint i = i0 + a; \\
      const uint2 wv = ww[a]; \\
      const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
      STEP \\
    } \\
  } \\
  sum += simd_shuffle_xor(sum, ushort(1)); \\
  sum += simd_shuffle_xor(sum, ushort(2)); \\
  sum += simd_shuffle_xor(sum, ushort(4)); \\
  sum += simd_shuffle_xor(sum, ushort(8)); \\
  sum += simd_shuffle_xor(sum, ushort(16)); \\
  if (lane == 0u) y[m * Wide + n] = bfloat(sum); }
""" + octetSteps + """
uint word = 0u, bits = mark[0];
_Pragma("clang loop unroll(disable)")
while (true) {
  while (bits == 0u && word + 1u < Mine) bits = mark[++word];
  if (bits == 0u) return;
  const uint n = (slice * Mine + word) * 32u + ctz(bits);
  bits &= bits - 1u;
  if (!odd) FORM(SMALL) else FORM(PLAIN)
}
"""

	/// The same with a list, as in `Qwen4ExpAccelQ8.listSource`: four SIMD groups share a row, SPAN of its outputs and the list of those that
	/// are open, and take four at a time from it. x and the octet sums lie in threadgroup memory. `againSource` reads 10 KB of them for every
	/// 64 outputs of a row, which was 28 of its 69 us (4096x2048, 128 rows).
	private static let againListSource = """
#define ALL _Pragma("clang loop unroll(full)")
const uint lane = thread_index_in_simdgroup, me = thread_position_in_threadgroup.x, sid = me >> 5u;
const uint m = threadgroup_position_in_grid.x % uint(W), first = threadgroup_position_in_grid.x / uint(W) * uint(SPAN);
constexpr uint P = uint(K / 256), Wide = uint(WORDS) * 32u, From = uint(FIRST) * 32u, Own = uint(SPAN) / 128u;      // outputs a lane looks after
static_assert(Own >= 1u && Own <= 16u && SPAN % 128 == 0 && K % 1024 == 0, "layout");
#if KEYS
// Two projections with an array each; the outputs of a list are of one of them.
static_assert(FIRST == 0 && KEYS % SPAN == 0, "one projection a list");
const uint begin = first < uint(KEYS) ? 0u : uint(KEYS), size = begin == 0u ? uint(KEYS) : Wide - uint(KEYS);
device bfloat* y = begin == 0u ? keys : values;
#define SLOT(o) (m * size + (o) - begin)
#elif PLACE
// The product's array: it has every other output of these words, and nothing else reads it before this launch is done.
static_assert(NY == WORDS * 32 && NT0 == FIRST, "a product of these words alone");
device bfloat* y = y1;
#define SLOT(o) (m * Wide + (o))
if (threadgroup_position_in_grid.x == 0u && me == 0u) made[0] = 1u;
#else
#define SLOT(o) (m * Wide + (o))
#endif
#if DIRECT
const device uint4* xt = (const device uint4*)(x + m * uint(K));
const device float* st = sp + m * uint(K / 8);
#else
threadgroup uint4 xt[K / 8];
threadgroup float st[K / 8];
#endif
threadgroup ushort list[SPAN];
#if !defined(LISTS)
threadgroup uint counts[4];
#endif
#if !TURNS
threadgroup atomic_uint next;
#endif
#if !DIRECT
ALL for (uint i = me; i < uint(K / 8); i += 128u) {
  xt[i] = ((const device uint4*)(x + m * uint(K)))[i];
  st[i] = sp[m * uint(K / 8) + i];
}
#endif
// From 133958f7 (akki). 1: every SIMD group reads the mask words of the span and counts the open outputs before its own by itself.
// 2: one SIMD group makes the list while all copy the row, open outputs too; the barrier then covers the row as well.
#if defined(LISTS)
static_assert(SPAN <= 1024, "a word a lane");
#if LISTS == 1
const uint word = first / 32u + lane;
const uint raw = lane < uint(SPAN / 32) && word < uint(WORDS) ? open[m * uint(NY / 32) + uint(FIRST - NT0) + word] : 0u;
const uint n = popcount(raw), offset = simd_prefix_exclusive_sum(n), total = simd_sum(n);
const uint c0 = first + me * Own, bit = c0 & 31u;
const ushort from_ = ushort((me * Own) >> 5u);
const uint data = simd_shuffle(raw, from_);
uint mine = (data >> bit) & ((1u << Own) - 1u);
const uint start = simd_shuffle(offset, from_) + popcount(data & ((1u << bit) - 1u));
#if !PLACE
if (c0 < Wide) {
  ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) y[SLOT(c0 + j)] = y1[m * uint(NY) + From - uint(NT0) * 32u + c0 + j];
}
#endif
for (uint at = start; mine != 0u; mine &= mine - 1u) list[at++] = ushort(c0 + ctz(mine));
threadgroup_barrier(mem_flags::mem_threadgroup);
#else
threadgroup uint opened;
if (sid == 0u) {
  const uint word = first / 32u + lane;
  const uint raw = lane < uint(SPAN / 32) && word < uint(WORDS) ? open[m * uint(NY / 32) + uint(FIRST - NT0) + word] : 0u;
  const uint n = popcount(raw), offset = simd_prefix_exclusive_sum(n), all = simd_sum(n);
  if (lane == 0u) opened = all;
  uint left = raw;
  for (uint at = offset; left != 0u; left &= left - 1u) list[at++] = ushort(32u * word + ctz(left));
}
#if PLACE
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint total = opened;
#else
const uint c0 = first + me * Own;
if (c0 < Wide) { ALL for (uint j = 0; j < Own; ++j) y[SLOT(c0 + j)] = y1[m * uint(NY) + From - uint(NT0) * 32u + c0 + j]; }
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint total = opened;
if (total == 0u) return;
threadgroup_barrier(mem_flags::mem_device);
#endif
#endif
#else
const uint c0 = first + me * Own;
uint mine = 0u;
if (c0 < Wide) {
  mine = (open[m * uint(NY / 32) + uint(FIRST - NT0) + (c0 >> 5u)] >> (c0 & 31u)) & ((1u << Own) - 1u);
  ALL for (uint j = 0; j < Own; ++j) if (((mine >> j) & 1u) == 0u) y[SLOT(c0 + j)] = y1[m * uint(NY) + From - uint(NT0) * 32u + c0 + j];
}
const uint count = popcount(mine), before = simd_prefix_exclusive_sum(count), all = simd_sum(count);
if (lane == 0u) counts[sid] = all;
#if !TURNS
if (me == 0u) atomic_store_explicit(&next, 0u, memory_order_relaxed);
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);
uint base = 0u, total = 0u;
ALL for (uint s = 0; s < 4u; ++s) {
  base += s < sid ? counts[s] : 0u;
  total += counts[s];
}
for (uint at = base + before; mine != 0u; mine &= mine - 1u) list[at++] = ushort(c0 + ctz(mine));
threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
if (total == 0u) return;
// a value outside 2^-93 ... 2^60: codes are then read as they are
const bool odd = simd_any(lane < P && wild[m * P + (lane < P ? lane : 0u)] != 0);
// BATCH outputs: 32 lanes, K / 256 fused octets each. Four steps of codes and coefficients are read ahead.
#if PAIRS
#define FETCH \\
  uint4 sb[BATCH]; \\
  ALL for (uint b = 0; b < uint(BATCH); ++b) sb[b] = ((const device uint4*)co)[(uint(N) + from[b]) * uint(K / 256) + i0 + (lane >> 3u)];
#define READ
#define USE \\
  const bfloat2 both = as_type<bfloat2>(sb[b][i]); \\
  const float4 s1 = float4(float(both.x)), b1 = float4(float(both.y));
#else
#define FETCH float scale[BATCH][4], bias[BATCH][4];
#define READ \\
  const uint at = from[b] * uint(K / 64) + 4u * (i0 + i) + (lane >> 3u); \\
  scale[b][i] = float(sc[at]); \\
  bias[b][i] = float(bi[at]);
#define USE \\
  const thread float* s1 = scale[b]; \\
  const thread float* b1 = bias[b];
#endif
#define FORM(STEP) \\
  _Pragma("clang loop unroll(disable)") \\
  for (uint i0 = 0; i0 < P; i0 += 4u) { \\
    uint4 xw[4]; \\
    uint2 ww[BATCH][4]; \\
    float sm[4]; \\
    FETCH \\
    ALL for (uint i = 0; i < 4u; ++i) { \\
      xw[i] = xt[(i0 + i) * 32u + lane]; \\
      sm[i] = st[(i0 + i) * 32u + lane]; \\
      ALL for (uint b = 0; b < uint(BATCH); ++b) { \\
        ww[b][i] = *(const device uint2*)((const device uchar*)codes + from[b] * uint(K) + (i0 + i) * 256u + 8u * lane); \\
        READ \\
      } \\
    } \\
    ALL for (uint i = 0; i < 4u; ++i) { \\
      const uint a = i; \\
      const float4 e = float4(as_type<bfloat4>(xw[i].xy)), f = float4(as_type<bfloat4>(xw[i].zw)); \\
      ALL for (uint b = 0; b < uint(BATCH); ++b) { \\
        const uint2 wv = ww[b][i]; \\
        USE \\
        float sum = four[b]; \\
        STEP \\
        four[b] = sum; \\
      } \\
    } \\
  }
""" + octetSteps + """
_Pragma("clang loop unroll(disable)")
#if TURNS
for (uint b0 = uint(BATCH) * sid; b0 < total; b0 += 4u * uint(BATCH)) {
#else
while (true) {
  uint b0 = 0u;
  if (lane == 0u) b0 = atomic_fetch_add_explicit(&next, uint(BATCH), memory_order_relaxed);
  b0 = simd_broadcast_first(b0);
  if (b0 >= total) return;
#endif
  uint to[BATCH], from[BATCH];
  float four[BATCH];
  ALL for (uint b = 0; b < uint(BATCH); ++b) {
    to[b] = uint(list[b0 + b < total ? b0 + b : b0]);
    from[b] = COLUMN(From + to[b]);
    four[b] = 0.0f;
  }
  if (!odd) { FORM(SMALL) } else { FORM(PLAIN) }
  // The lanes in pairs. While a lane has more than one sum it keeps half of them and gives the others to the lane it is paired with.
  ALL for (uint b = 1; b < uint(BATCH); b *= 2u) {
    ALL for (uint r = 0; r < uint(BATCH / 2) / b; ++r) {
      const bool high = (lane & b) != 0u;
      const float keep = high ? four[2u * r + 1u] : four[2u * r], give = high ? four[2u * r] : four[2u * r + 1u];
      four[r] = keep + simd_shuffle_xor(give, ushort(b));
    }
  }
  float v = four[0];
  ALL for (uint b = uint(BATCH); b < 32u; b *= 2u) v += simd_shuffle_xor(v, ushort(b));
  if (lane < uint(BATCH) && b0 + lane < total) y[SLOT(to[lane])] = bfloat(v);
}
"""
}
