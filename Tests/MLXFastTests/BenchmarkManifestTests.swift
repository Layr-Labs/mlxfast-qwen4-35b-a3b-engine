import Foundation
import Testing

private func repoRootRelative(_ path: String) -> String { path }

private func loadJSONObject(atRepoPath path: String) throws -> [String: Any] {
    let data = try Data(contentsOf: URL(fileURLWithPath: repoRootRelative(path)))
    let object = try JSONSerialization.jsonObject(with: data)
    guard let dict = object as? [String: Any] else {
        Issue.record("\(path) did not decode to a JSON object")
        return [:]
    }
    return dict
}

@Suite("benchmark.json manifest")
struct BenchmarkManifestTests {

    @Test
    func manifestParsesAndCarriesRequiredKeys() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")

        let requiredStringKeys = [
            "name", "description", "category", "direction", "scorePath", "contractPath",
            "staticReviewTrackId", "trackId",
        ]
        for key in requiredStringKeys {
            #expect(manifest[key] is String, "benchmark.json[\(key)] must be a string")
        }

        #expect(manifest["schemaVersion"] as? Int == 1)
        #expect(manifest["direction"] as? String == "+")
        #expect(manifest["category"] as? String == "swift")
        #expect(manifest["trackId"] as? String == "qwen4-35b-a3b-mlx-v1")

        #expect(manifest["editablePaths"] is [String])
        #expect((manifest["editablePaths"] as? [String])?.isEmpty == false)
        #expect(manifest["setupCommand"] is [String])
        #expect(manifest["benchmarkCommand"] is [String])
        #expect(manifest["scoring"] is [String: Any])

        let runner = try #require(manifest["runner"] as? [String: Any])
        #expect(runner["provider"] as? String == "github-actions")
        #expect(runner["workflow"] as? String == "benchmark.yml")
    }

    @Test
    func everyEditablePathExistsInTree() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = try #require(manifest["editablePaths"] as? [String])
        #expect(editablePaths.count == 4, "editablePaths count drifted; update deliberately if surface changed")

        let fm = FileManager.default
        for path in editablePaths {
            #expect(fm.fileExists(atPath: path), "editablePaths entry does not exist in tree: \(path)")
        }
    }

    @Test
    func optionalEditablePathsIsSubsetOfEditablePaths() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = Set(try #require(manifest["editablePaths"] as? [String]))
        let optionalPaths = try #require(manifest["optionalEditablePaths"] as? [String])
        #expect(!optionalPaths.isEmpty)
        for path in optionalPaths {
            #expect(editablePaths.contains(path), "optionalEditablePaths entry \(path) is not also an editablePaths entry")
        }
    }

    @Test
    func editablePathsHaveNoDuplicatesOrNesting() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = try #require(manifest["editablePaths"] as? [String])

        #expect(Set(editablePaths).count == editablePaths.count, "editablePaths contains a duplicate entry")

        func isEqualOrDescendant(_ candidate: String, of other: String) -> Bool {
            candidate == other || candidate.hasPrefix(other + "/")
        }

        for i in editablePaths.indices {
            for j in editablePaths.indices where i != j {
                let a = editablePaths[i]
                let b = editablePaths[j]
                #expect(
                    !isEqualOrDescendant(a, of: b),
                    "editablePaths entries overlap/nest: \(a) is inside \(b)"
                )
            }
        }
    }

    @Test
    func scorePathIsNotInsideAnyEditablePath() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = try #require(manifest["editablePaths"] as? [String])
        let scorePath = try #require(manifest["scorePath"] as? String)

        for editable in editablePaths {
            let insideEditable = scorePath == editable || scorePath.hasPrefix(editable + "/")
            #expect(!insideEditable, "scorePath \(scorePath) is inside editablePaths entry \(editable)")
        }
    }

    @Test
    func contractPathExistsAndTrackIdMatches() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let contractPath = try #require(manifest["contractPath"] as? String)
        #expect(FileManager.default.fileExists(atPath: contractPath))

        let contract = try loadJSONObject(atRepoPath: contractPath)
        let contractTrackId = try #require(contract["track_id"] as? String)
        let manifestTrackId = try #require(manifest["trackId"] as? String)
        #expect(contractTrackId == manifestTrackId)
    }

    @Test
    func byteBudgetMatchesTrustedEnforcerDefaults() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let budget = try #require(manifest["editableSurfaceByteBudget"] as? [String: Any])

        #expect(budget["maxTotalBytes"] as? Int == 15_000_000)
        #expect(budget["maxFileBytes"] as? Int == 524_288)
        #expect(budget["maxGrowthBytes"] as? Int == 262_144)
        #expect(budget["exemptPathMaxBytes"] as? Int == 512_000_000)
        #expect(budget["exemptPathMaxFileBytes"] as? Int == 100_000_000)
        #expect(budget["exemptPaths"] == nil)
    }

    @Test
    func headWeightDirectoriesAndRunnersAreNotEditable() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = try #require(manifest["editablePaths"] as? [String])
        let optionalPaths = try #require(manifest["optionalEditablePaths"] as? [String])
        let budget = try #require(manifest["editableSurfaceByteBudget"] as? [String: Any])
        let exemptPaths = (budget["exemptPaths"] as? [String]) ?? []

        let forbiddenDirectories = [
            "mtp-head",
            "dflash-head",
            "Vendor/mlx-swift-lm/Libraries/MLXRunners",
        ]
        for bucket in [
            ("editablePaths", editablePaths),
            ("optionalEditablePaths", optionalPaths),
            ("editableSurfaceByteBudget.exemptPaths", exemptPaths),
        ] {
            for entry in bucket.1 {
                for directory in forbiddenDirectories {
                    #expect(
                        entry != directory && !entry.hasPrefix(directory + "/"),
                        "\(bucket.0) entry \(entry) reaches trusted directory \(directory)"
                    )
                }
            }
        }

        for declaration in ["mtp-head.manifest.json"] {
            #expect(editablePaths.contains(declaration))
            #expect(optionalPaths.contains(declaration))
        }
    }

    @Test
    func enforcedSurfaceStaysUnderTotalCap() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = try #require(manifest["editablePaths"] as? [String])
        let budget = try #require(manifest["editableSurfaceByteBudget"] as? [String: Any])
        let maxTotalBytes = try #require(budget["maxTotalBytes"] as? Int)

        let fm = FileManager.default
        var totalBytes = 0
        for path in editablePaths {
            var isDirectory = ObjCBool(false)
            guard fm.fileExists(atPath: path, isDirectory: &isDirectory) else { continue }
            if !isDirectory.boolValue {
                totalBytes += (try fm.attributesOfItem(atPath: path)[.size] as? Int) ?? 0
                continue
            }
            guard let enumerator = fm.enumerator(atPath: path) else { continue }
            while enumerator.nextObject() != nil {
                guard enumerator.fileAttributes?[.type] as? FileAttributeType == .typeRegular else {
                    continue
                }
                totalBytes += (enumerator.fileAttributes?[.size] as? NSNumber)?.intValue ?? 0
            }
        }

        #expect(totalBytes < maxTotalBytes, "enforced at-rest editable surface (\(totalBytes) B) is above maxTotalBytes (\(maxTotalBytes) B)")
        #expect(
            maxTotalBytes - totalBytes >= 4_194_304,
            "maxTotalBytes leaves \(maxTotalBytes - totalBytes) B of margin over the \(totalBytes) B at-rest surface, below 4 MiB launch headroom minimum"
        )
    }

    @Test
    func benchdGitlinkPathIsNeverEditable() throws {
        let manifest = try loadJSONObject(atRepoPath: "benchmark.json")
        let editablePaths = try #require(manifest["editablePaths"] as? [String])
        for path in editablePaths {
            #expect(path != "benchd" && !path.hasPrefix("benchd/"))
            #expect(path != ".gitmodules")
            #expect(path != "benchd.pin")
            #expect(path != "benchd-bin" && !path.hasPrefix("benchd-bin/"))
        }
    }
}
