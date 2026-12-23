// Copyright © 2026 Eigen Labs.

import Foundation
import MLXLMCommon

/// The products of a wide round whose codes go to the matrix units as INT8 (`Qwen4ExpCodeBytes`), offered to the rehearsal together, one choice a width.
/// Each has passed its own comparison on every layer, but alone it saves less than a rehearsed round can show. So whole rounds choose among none of them,
/// all of them, and all but the experts' own (the routed experts' down and the shared expert's three projections), should those lose what the others win.
/// `DARKBLOOM_QWEN4_BYTE_GROUP=0`: not offered, the codes stay FP16. `force`: all of them serve and nothing is offered (bit comparisons).
enum Qwen4ExpByteGroup {
	private static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_BYTE_GROUP"] ?? "1").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

	/// Behind the last change to any of these plans, before the rehearsal.
	static func offer(_ layers: [Qwen4ExpDecoderLayer]) {
		typealias Bytes = Qwen4ExpCodeBytes
		guard !["0", "false", "off", "no"].contains(mode) else { return }
		for w in [128, 104, 24] {
			// The mixers put their two launches in by themselves; nothing else changes those once they are loaded.
			let mixers = Qwen4ExpHCFused.codesAsBytes[w]
			let held = Bytes.held[w] ?? [:], outside = (held[.outside] ?? []) + (mixers == nil ? [] : ["mixers"]), experts = held[.experts] ?? []
			func put(_ parts: Set<Bytes.Part>) {
				Bytes.put(w, parts)
				mixers?(parts.contains(.outside))
			}
			var options: [(name: String, parts: Set<Bytes.Part>)] = [("FP16", [])]
			if !outside.isEmpty, !experts.isEmpty { options.append(("bytes", [.outside, .experts])) }
			if !outside.isEmpty { options.append((experts.isEmpty ? "bytes" : "bytes but for the experts", [.outside])) }
			if outside.isEmpty, !experts.isEmpty { options.append(("bytes", [.experts])) }
			guard options.count > 1 else { continue }
			FileHandle.standardError.write(Data(
				"[qwen4-bytes] W=\(w): \((outside + experts).joined(separator: ", ")) \(mode == "force" ? "serve" : "offered together")\n".utf8))
			if mode == "force" {
				put(options[1].parts)
				// The load's traces keep the launches they were built with.
				for layer in layers { layer.wideExperts.reset(windows: w / 4) }
				continue
			}
			// More rounds a sample than one: the gain adds up faster than the noise does.
			let choices = options
			Qwen4ExpRehearsal.offer("codes for the matrix units", on: .rounds(Array(repeating: w, count: w == 24 ? 4 : 2)), choices.map(\.name), first: true) {
				put(choices[$0].parts)
			}
		}
	}
}
