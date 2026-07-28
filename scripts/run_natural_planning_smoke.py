from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainagent.config import load_config
from brainagent.llm import TransformersJSONClient
from brainagent.prompts import subagent_plan_messages
from brainagent.registry import registry
from brainagent.schemas import sanitize, validate_plan
from brainagent.verifier import PrimeMinister

# Importing the tool module populates the shared registry.
from brainagent import tools as _registered_tools  # noqa: F401,E402


DEFAULT_SUITE = PROJECT_ROOT / "benchmarks" / "eeg_workflow_reliability_v0.1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "initial_experiments" / "natural_qwen3_4b"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(sanitize(record), ensure_ascii=False) + "\n")


def _completed_keys(path: Path) -> set[tuple[str, int]]:
    completed: set[tuple[str, int]] = set()
    if not path.exists():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        completed.add((str(record["case_id"]), int(record["repeat"])))
    return completed


def _summarize(records_path: Path, model: str, suite: Path) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    successful = [item for item in records if item["status"] == "ok"]
    verdicts = Counter(item["review"]["verdict"] for item in successful)
    constraints = Counter(
        violation["constraint_id"]
        for item in successful
        for violation in item["review"]["violations"]
    )
    amended = [item for item in successful if item["review"]["verdict"] == "AMEND"]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suite": str(suite.resolve()),
        "model": model,
        "record_count": len(records),
        "successful_count": len(successful),
        "failure_count": len(records) - len(successful),
        "verdict_counts": dict(sorted(verdicts.items())),
        "natural_violation_rate": (
            sum(value for key, value in verdicts.items() if key != "APPROVE")
            / max(1, len(successful))
        ),
        "repair_success_rate": (
            sum(
                bool(item["review"]["valid_after_repair"])
                for item in amended
            )
            / max(1, len(amended))
        ),
        "mean_generation_seconds": (
            sum(float(item["generation_seconds"]) for item in successful)
            / max(1, len(successful))
        ),
        "constraint_counts": dict(sorted(constraints.items())),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_count": torch.cuda.device_count(),
            "gpus": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        },
        "records_path": str(records_path.resolve()),
        "note": (
            "Diagnostic natural-planning smoke result. Prime Minister outputs "
            "are not independent ground truth and must not be reported as paper evidence."
        ),
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate natural EEG plans with a local model and review them before execution."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "default.yaml"))
    parser.add_argument("--suite", default=str(DEFAULT_SUITE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    suite_path = Path(args.suite).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    records_path = output_dir / "records.jsonl"
    summary_path = output_dir / "summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        records_path.unlink(missing_ok=True)
        summary_path.unlink(missing_ok=True)

    cases = _read_json(suite_path)
    if args.limit > 0:
        cases = cases[: args.limit]
    completed = _completed_keys(records_path)
    client = TransformersJSONClient(
        args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        retries=int(config["llm"].get("json_retries", 2)),
    )
    verifier = PrimeMinister.from_config(config)

    for repeat in range(1, args.repeats + 1):
        for case in cases:
            key = (str(case["case_id"]), repeat)
            if key in completed:
                continue
            started = time.perf_counter()
            base = {
                "case_id": case["case_id"],
                "repeat": repeat,
                "source_category": case["category"],
                "agent": case["agent"],
                "task": case["task"],
                "initial_state": case.get("initial_state", {}),
                "model": args.model,
            }
            try:
                messages = subagent_plan_messages(
                    case["agent"],
                    case["task"],
                    registry.schemas_for(case["agent"]),
                    [],
                    case.get("initial_state", {}),
                )
                plan = client.generate(messages, args.model, validate_plan)
                generated_at = time.perf_counter()
                review = verifier.review(
                    case["agent"],
                    case["task"],
                    plan,
                    case.get("initial_state", {}),
                )
                record = {
                    **base,
                    "status": "ok",
                    "candidate_plan": plan,
                    "generation_seconds": generated_at - started,
                    "review_seconds": time.perf_counter() - generated_at,
                    "review": review.to_dict(),
                }
            except Exception as exc:
                record = {
                    **base,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "generation_seconds": time.perf_counter() - started,
                }
            _append_jsonl(records_path, record)
            print(
                json.dumps(
                    {
                        "case_id": case["case_id"],
                        "repeat": repeat,
                        "status": record["status"],
                        "verdict": record.get("review", {}).get("verdict"),
                        "seconds": round(float(record["generation_seconds"]), 3),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    summary = _summarize(records_path, args.model, suite_path)
    summary_path.write_text(
        json.dumps(sanitize(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
