// Copyright © 2026 Eigen Labs.
//
// Launches whose threadgroups are a whole number a core.
//
// The GPU deals a launch's threadgroups to its cores once and the busiest core sets the time. Where their number is no multiple of the cores, some cores
// stand idle at the end. The tiles, their steps and the places they write are those of the launch it stands for; only which threadgroup has which tiles
// changes. Each serves once the comparison at load held.
import MLX
import MLXFast

enum Qwen4ExpCoreDeal {
	/// From the I/O registry; nil: every launch as it was.
	static let cores: Int? = GLM5NextKDAPrefillKernel.gpuCoreCount

	/// `up`: the mixers' up.
	enum Part { case up }
	/// `perCore`: threadgroups a core. `below`: a threadgroup's tiles below each other, along the rows, else beside each other, along the outputs.
	/// `lines`: rows of the grid. `DARKBLOOM_QWEN4_<key>=0`: that launch as it was.
	private static let choices: [(part: Part, width: Int, perCore: Int, below: Bool, lines: Int, key: String)] = [
		(.up, 104, 9, true, 2, "DEAL_UP_104"),
	]

	struct Groups {
		let tiles: Int, count: Int, columns: Int, lines: Int, below: Bool
		/// The most tiles of a threadgroup, and its SIMD groups, of which some have none.
		var most: Int { (tiles + count - 1) / count }
		var slots: Int { lines == 1 ? most : max(most, 5) }
		var threads: (Int, Int, Int) { (32 * slots * columns, lines, 1) }
		/// Metal: the threadgroup and `at`, the SIMD group's tile. The larger threadgroups go first.
		func text(group: String = "threadgroup_position_in_grid.y * COLUMNSu + threadgroup_position_in_grid.x", own: String = "own") -> String {
			let least: Int = tiles / count, more: Int = tiles - least * count
			let number: String = group.replacingOccurrences(of: "COLUMNS", with: "\(columns)")
			return """
// \(count) threadgroups for \(tiles) tiles, a whole number a core: the first \(more) have \(least + 1), the others \(least).
const uint group = \(number), at = group * \(least)u + min(group, \(more)u) + \(own);
if (\(own) >= \(least)u + (group < \(more)u ? 1u : 0u)) return;

"""
		}
	}

	/// `today`: the threadgroups of the launch as it stands. `memory`: bytes of threadgroup memory a tile. nil where today's are even already, or where
	/// the GPU would not deal these evenly: it takes blocks of eight along a row and blocks of two down two rows of more than 128 threads each, and
	/// gives them to four clusters of cores in turn.
	static func groups(_ part: Part, rows w: Int, tiles: Int, today: Int, memory: Int = 0) -> Groups? {
		guard let choice = choices.first(where: { $0.part == part && $0.width == w }), Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_" + choice.key),
			let cores, cores > 0, today % cores != 0 else { return nil }
		let count: Int = choice.perCore * cores
		guard tiles >= count, count % choice.lines == 0, choice.lines == 1 ? count % 32 == 0 : cores % 8 == 0 else { return nil }
		let made = Groups(tiles: tiles, count: count, columns: count / choice.lines, lines: choice.lines, below: choice.below)
		return made.most * memory <= 32768 && made.slots <= 16 ? made : nil
	}
}
