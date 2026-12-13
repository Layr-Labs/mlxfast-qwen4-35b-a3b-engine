import Foundation
import MLXLLM
import MLXLMCommon
import MLXRunners
import Testing

@Suite("Qwen4Runner contract")
struct Qwen4RunnerContractTests {

    @Test("RunnerRegistry resolves Qwen4Runner for qwen4_moe and qwen4_moe_text")
    func runnerRegistryResolvesQwen4() throws {
        #expect(Qwen4Runner.manifest.runnerID == "layr/qwen4-35b-a3b")
        #expect(Qwen4Runner.manifest.modelTypes.contains("qwen4_moe"))
        #expect(Qwen4Runner.manifest.modelTypes.contains("qwen4_moe_text"))
        #expect(Qwen4Runner.manifest.kvBackends == [.paged])
        #expect(Qwen4Runner.manifest.decoders.map(\.mode) == ["serial", "mtp"])
        let mtpDecl = try #require(Qwen4Runner.manifest.decoders.first { $0.mode == "mtp" })
        #expect(mtpDecl.drafter == .embeddedHead)
        #expect(mtpDecl.depth == 1 ... 3)

        let byOuter = try RunnerRegistry.shared.resolve(modelType: "qwen4_moe")
        #expect(byOuter.manifest.runnerID == "layr/qwen4-35b-a3b")

        let byText = try RunnerRegistry.shared.resolve(modelType: "qwen4_moe_text")
        #expect(byText.manifest.runnerID == "layr/qwen4-35b-a3b")
    }

    @Test("Qwen4Runner defaults decodeStepsBetweenChunks to 2 and respects env override")
    func decodeStepsBetweenChunksResolution() {
        #expect(Qwen4Runner.resolvedDecodeStepsBetweenChunks(environment: [:]) == 2)
        #expect(
            Qwen4Runner.resolvedDecodeStepsBetweenChunks(
                environment: ["DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS": "4"]
            ) == 4
        )
        #expect(
            Qwen4Runner.resolvedDecodeStepsBetweenChunks(
                environment: ["DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS": "0"]
            ) == 0
        )
        #expect(
            Qwen4Runner.resolvedDecodeStepsBetweenChunks(
                environment: ["DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS": "-1"]
            ) == 2
        )
        #expect(
            Qwen4Runner.resolvedDecodeStepsBetweenChunks(
                environment: ["DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS": "invalid"]
            ) == 2
        )
    }

    @Test("Qwen4ExpMetalHeaders.validateResources succeeds with bundled Qwen4Metal headers")
    func qwen4MetalHeadersValidate() throws {
        try Qwen4ExpMetalHeaders.validateResources()
    }
}
