#!/usr/bin/env python3
"""Author Qwen 4 35B-A3B goldens from two identical native M5 Max resident boots.

Independent Python reference parity on the pinned NVFP4 checkpoint is waived by
organizer ruling (`docs/qwen4-native-port.md`); every prompt is accepted only
when two fresh sandboxed resident boots agree bit-for-bit on all 129 greedy
tokens (free-run and teacher-forced) and all 65 top-8 logit distributions.

Pool layout:
  - pool-1..pool-3          -> live timed goldens (3 pairs)
  - pool-4..pool-6          -> reserve refresh goldens (3)
  - hidden-correctness      -> distinct hidden correctness golden (NOT live-1)
  - warmup (optional)       -> warmup golden (1)
"""
import argparse
import hashlib
import json
from pathlib import Path

MODEL_REPO = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
MODEL_REV = "1818a053e7a73515b84be7661dd628c4db7e375f"


def digest(path: Path) -> dict:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def verify_two_boots(name: str, first: dict, second: dict) -> None:
    assert first["tokens"] == second["tokens"] == first["free_run_tokens"] == second["free_run_tokens"], (
        f"{name}: two-boot greedy token determinism failed"
    )
    assert len(first["tokens"]) == 129 and len(first["prompt_tokens"]) == 512, (
        f"{name}: unexpected geometry prompt={len(first['prompt_tokens'])} tokens={len(first['tokens'])}"
    )
    assert first["prompt_tokens"] == second["prompt_tokens"], f"{name}: prompt_tokens differ across boots"
    assert len(first["top_logits"]) == len(second["top_logits"]) == 65, f"{name}: expected 65 top-8 logit vectors"
    for expected, observed in zip(first["top_logits"], second["top_logits"]):
        x = {r["token"]: r["logit"] for r in expected}
        y = {r["token"]: r["logit"] for r in observed}
        assert sorted(x.values()) == sorted(y.values()), f"{name}: top-8 logit values differ across boots"
        assert all(x[t] == y[t] for t in x.keys() & y.keys()), f"{name}: shared top-8 logits differ"
        assert all(x[t] == min(x.values()) for t in x.keys() - y.keys()), f"{name}: non-tie diff in boot 1"
        assert all(y[t] == min(y.values()) for t in y.keys() - x.keys()), f"{name}: non-tie diff in boot 2"


def build_golden_doc(name: str, capture: dict) -> dict:
    ids = capture["prompt_tokens"]
    tokens = capture["tokens"]
    return {
        "version": 1,
        "model_type": "qwen4_moe",
        "model_provenance": {
            "repository": MODEL_REPO,
            "revision": MODEL_REV,
        },
        "cases": [{"name": name, "prompt_tokens": ids, "expected_tokens": tokens[:64]}],
        "correctness_gates": {
            "free_run": [
                {
                    "name": f"{name}-free-run",
                    "prompt_tokens": ids,
                    "expected_tokens": tokens,
                    "exact_prefix_tokens": 129,
                }
            ]
        },
        "benchmark": {
            "prefill_prompt_tokens": ids,
            "expected_prefill_token": tokens[0],
            "decode_seed_tokens": ids,
            "expected_decode_seed_token": tokens[0],
            "expected_decode_tokens": tokens[1:],
        },
    }


def author_one(captures: Path, out: Path, name: str, role: str) -> dict:
    first = json.loads((captures / f"{name}.swift-boot-1.json").read_text())
    second = json.loads((captures / f"{name}.swift-boot-2.json").read_text())
    verify_two_boots(name, first, second)
    path = out / f"{name}.golden.json"
    path.write_text(json.dumps(build_golden_doc(name, first), indent=2) + "\n")
    return {
        "id": name,
        "role": role,
        "file": path.name,
        "seed_tokens": 512,
        "decode_steps": 128,
        "correctness_steps": 64,
        **digest(path),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--captures", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--contract", required=True)
    a = p.parse_args()
    captures = Path(a.captures)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pool_entries = []
    for i in range(1, 7):
        role = "live" if i <= 3 else "refresh"
        pool_entries.append(author_one(captures, out, f"pool-{i}", role))

    hidden_entry = author_one(captures, out, "hidden-correctness", "hidden_correctness")
    assert hidden_entry["sha256"] not in {e["sha256"] for e in pool_entries}, (
        "hidden-correctness golden must be distinct from timed_prompt_pool entries"
    )

    extra_entries = []
    if (captures / "warmup.swift-boot-1.json").exists():
        extra_entries.append(author_one(captures, out, "warmup", "warmup"))

    contract = Path(a.contract)
    fixture = json.loads(contract.read_text())
    fixture["timed_prompt_pool"] = [
        {
            "r2_path": "correctness_prompts/qwen4-35b-a3b-mlx-v1/" + e["file"],
            "sha256": e["sha256"],
            "bytes": e["bytes"],
        }
        for e in pool_entries
    ]
    fixture["hidden_correctness_golden"] = {
        "sha256": hidden_entry["sha256"],
        "bytes": hidden_entry["bytes"],
    }
    contract.write_text(json.dumps(fixture, indent=2) + "\n")
    (out / "pool-manifest.json").write_text(
        json.dumps(
            {
                "track_id": "qwen4-35b-a3b-mlx-v1",
                "entries": pool_entries + [hidden_entry] + extra_entries,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"authored {len(pool_entries)} pool goldens (3 live + 3 refresh) + 1 distinct hidden correctness golden"
        + (f" + {len(extra_entries)} warmup golden" if extra_entries else "")
    )


if __name__ == "__main__":
    main()
