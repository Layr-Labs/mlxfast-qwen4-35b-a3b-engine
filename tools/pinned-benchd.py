#!/usr/bin/env python3
"""Resolve the already staged benchmarker. Fail closed; never download."""
import hashlib
import json
import os
from pathlib import Path
import sys

EXPECTED = "aa7da928c7bfe034057dc8ec854cd36d214be022908170b1df7180d3a1d49e7f"
COMMIT = "3101418f95eb074cc9c100f8dc61cc85cc924155"


def resolve_benchd_path() -> Path:
    if os.environ.get("BENCHD"):
        return Path(os.environ["BENCHD"]).expanduser().resolve()
    if os.environ.get("BENCHD_BIN_DIR"):
        return (Path(os.environ["BENCHD_BIN_DIR"]).expanduser() / "benchd").resolve()
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "benchd-bin" / "benchd",
        Path.home() / "qwen4-35b-a3b-mlx-challenge" / "benchd-bin" / "benchd",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


path = resolve_benchd_path()
manifest = json.loads(path.with_name("benchd.manifest.json").read_text())
if manifest["source_commit"] != COMMIT or manifest["sha256"] != EXPECTED:
    sys.exit("pinned-benchd: manifest identity mismatch")
data = path.read_bytes()
if hashlib.sha256(data).hexdigest() != EXPECTED or len(data) != manifest["bytes"]:
    sys.exit("pinned-benchd: binary identity mismatch")
print(path)
