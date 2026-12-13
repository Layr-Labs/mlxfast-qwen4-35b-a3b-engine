// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "mlxfast-qwen4-35b-a3b-engine",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "mlxfast-swift", targets: ["MLXFastCLI"]),
        .executable(name: "bench-worker", targets: ["BenchWorker"]),
        .library(name: "MLXFastCore", targets: ["MLXFastCore"]),
        .library(name: "MLXFastEngine", targets: ["MLXFastEngine"]),
        .library(name: "MLXFastTransform", targets: ["MLXFastTransform"]),
        .library(name: "MLXFastHarness", targets: ["MLXFastHarness"]),
    ],
    dependencies: [
        // Plain vendored trees cut from Dark Bloom v0.10.23 RC
        // (Layr-Labs/d-inference#2956 078b094a04 / merged dev 0ad276ec1157):
        //   - Vendor/mlx-swift: Layr-Labs/mlx-swift @ b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8
        //     (with nested Layr-Labs/mlx @ 72dffa2dbbdce95601fd84f5e8b6d7b4ec97a11b
        //      and Layr-Labs/mlx-c @ 2ac897e34495c924f9cecfa93fffaf4316bbcb91)
        //   - Vendor/mlx-swift-lm: Layr-Labs/mlx-swift-lm @ 0abe55cab0bcc5227510dc30e73a344fd617296e
        //     plus engine-local MLXRunners (tokenizer-free Qwen4Runner) and
        //     record-only MTP per-round audit hooks.
        // traits: [] matches d-inference (omits FoundationModelsIntegration / xgrammar).
        .package(path: "Vendor/mlx-swift-lm", traits: []),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.3.3"),
    ],
    targets: [
        .testTarget(
            name: "Qwen4RunnerTests",
            dependencies: [
                .product(name: "MLXRunners", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
            ],
            path: "Tests/Qwen4RunnerTests"
        ),
        .target(name: "MLXFastCore"),
        .target(
            name: "MLXFastEngine",
            dependencies: [
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXRunners", package: "mlx-swift-lm"),
            ]
        ),
        .target(
            name: "MLXFastTransform",
            dependencies: ["MLXFastCore"]
        ),
        .target(
            name: "MLXFastHarness",
            dependencies: [
                "MLXFastCore",
                "MLXFastTransform",
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "Sources/MLXFastTrustedHarness",
            swiftSettings: [
                .define("MLXFAST_TRUSTED_HARNESS")
            ]
        ),
        .executableTarget(
            name: "MLXFastCLI",
            dependencies: [
                "MLXFastCore",
                "MLXFastTransform",
                "MLXFastHarness",
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "BenchWorker",
            dependencies: [
                "MLXFastEngine",
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXRunners", package: "mlx-swift-lm"),
            ]
        ),
        .testTarget(
            name: "MLXFastTests",
            dependencies: [
                "MLXFastCore",
                "MLXFastEngine",
                "MLXFastTransform",
                "MLXFastHarness",
            ]
        ),
    ]
)
