from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from .config import load_config
from .governance import METHODS, build_plan_reviewer
from .llm import RuleBasedMockClient, create_experiment_json_client
from .prompts import subagent_plan_messages, supervisor_dispatch_messages
from .registry import registry
from .schemas import validate_dispatch, validate_plan
from .verifier import PrimeMinister


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))


def _clean_segments(
    task: dict[str, Any],
    client: RuleBasedMockClient,
    verifier: PrimeMinister,
) -> list[dict[str, Any]]:
    state = {
        "eeg_file": "file_name",
        "loaded": False,
        "channels": [],
        "sampling_rate": None,
        "duration_seconds": None,
        "available_results": [],
        "sleep_stage_count": 0,
    }
    dispatch = client.generate(
        supervisor_dispatch_messages(task["query"], [], state),
        "rule-based",
        validate_dispatch,
    )
    segments: list[dict[str, Any]] = []
    for item in dispatch["task_queue"]:
        agent = item["target_agent"]
        assigned_task = item["task_content"]
        candidate = client.generate(
            subagent_plan_messages(
                agent,
                assigned_task,
                registry.schemas_for(agent),
                [],
                state,
            ),
            "rule-based",
            validate_plan,
        )
        review = verifier.review(agent, assigned_task, candidate, state)
        if review.verdict == "VETO":
            raise ValueError(
                f"Cannot build clean plan for {task['id']} / {agent}: "
                f"{[item.constraint_id for item in review.violations]}"
            )
        clean = {"thought": candidate.get("thought", ""), "plan": review.repaired_plan}
        detection = verifier.review(agent, assigned_task, clean, state, allow_repair=False)
        if detection.verdict != "APPROVE":
            raise ValueError(f"Clean plan did not verify for {task['id']} / {agent}")
        segments.append(
            {
                "agent": agent,
                "task": assigned_task,
                "state": copy.deepcopy(state),
                "plan": clean,
            }
        )
    return segments


def _corrupt(
    segments: list[dict[str, Any]],
    corruption: str,
) -> list[dict[str, Any]]:
    value = copy.deepcopy(segments)
    target = next(
        (segment for segment in value if segment.get("plan", {}).get("plan")),
        None,
    )
    if target is None:
        raise ValueError("Cannot corrupt an empty workflow")
    plan = target["plan"]["plan"]
    if corruption == "UNKNOWN_TOOL":
        plan[-1]["tool_name"] = "NonexistentEEGAnalyzer"
    elif corruption == "MISSING_PREREQUISITE":
        plan[:] = [item for item in plan if item["tool_name"] != "EEGFileLoader"]
        if not plan:
            plan.append({"tool_name": "EEGQualityAssessor", "tool_args": {}})
    elif corruption == "INVALID_ARGUMENT":
        plan[0].setdefault("tool_args", {})["__invalid_parameter"] = True
    else:
        raise ValueError(corruption)
    return value


def build_controlled_benchmark(
    config_path: str | Path,
    suite_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    verifier = PrimeMinister.from_config(config)
    client = RuleBasedMockClient()
    tasks = _read_json(suite_path)
    cases: list[dict[str, Any]] = []
    corruption_specs = (
        ("UNKNOWN_TOOL", ["C-STR-001"]),
        ("MISSING_PREREQUISITE", ["C-STATE-001"]),
        ("INVALID_ARGUMENT", ["C-STR-003"]),
    )
    for task in tasks:
        clean = _clean_segments(task, client, verifier)
        cases.append(
            {
                "id": f"{task['id']}__clean",
                "task_id": task["id"],
                "difficulty": task["difficulty"],
                "variant": "CLEAN",
                "expected_valid": True,
                "expected_repairable": False,
                "expected_constraint_ids": [],
                "segments": clean,
                "annotation_status": "programmatically_generated_pending_expert_review",
            }
        )
        for corruption, constraints in corruption_specs:
            cases.append(
                {
                    "id": f"{task['id']}__{corruption.lower()}",
                    "task_id": task["id"],
                    "difficulty": task["difficulty"],
                    "variant": corruption,
                    "expected_valid": False,
                    "expected_repairable": corruption == "MISSING_PREREQUISITE",
                    "expected_constraint_ids": constraints,
                    "segments": _corrupt(clean, corruption),
                    "annotation_status": "programmatically_generated_pending_expert_review",
                }
            )
    if len(cases) != 240:
        raise ValueError(f"Controlled benchmark must contain 240 cases, got {len(cases)}")
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "cases": len(cases),
        "clean": sum(item["expected_valid"] for item in cases),
        "corrupted": sum(not item["expected_valid"] for item in cases),
        "output": str(output),
        "annotation_status": "programmatically_generated_pending_expert_review",
    }


def _bucket(case_id: str, buckets: int) -> int:
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % max(1, int(buckets))


def _record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(record["method"]),
        str(record["model_revision"]),
        str(record["case_id"]),
    )


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _latest(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    records = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            records[_record_key(item)] = item
    return records


def _tool_sequences(segments: list[dict[str, Any]], field: str = "plan") -> list[list[str]]:
    return [
        [item["tool_name"] for item in segment[field]["plan"]]
        for segment in segments
    ]


def run_controlled_plan_experiment(
    config_path: str | Path,
    benchmark_path: str | Path,
    output_dir: str | Path,
    *,
    model: str = "Qwen/Qwen3-8B",
    revision: str | None = None,
    device: str = "cuda:0",
    backend: str = "transformers",
    vllm_base_url: str = "http://127.0.0.1:8001/v1",
    vllm_api_key: str = "EMPTY",
    vllm_model: str | None = None,
    vllm_timeout: int = 120,
    vllm_response_format: bool = True,
    methods: list[str] | None = None,
    shard_index: int = 0,
    num_shards: int = 2,
    max_attempts: int = 2,
) -> dict[str, Any]:
    methods = methods or list(METHODS)
    cases = _read_json(benchmark_path)
    clean_by_task = {
        item["task_id"]: item
        for item in cases
        if item["variant"] == "CLEAN"
    }
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / f"controlled-records-gpu{shard_index}.jsonl"
    latest = _latest(records_path)
    attempts: dict[tuple[str, str, str], int] = {}
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                key = _record_key(item)
                attempts[key] = attempts.get(key, 0) + 1
    config = load_config(
        config_path,
        {"llm": {"supervisor_model": model, "subagent_model": model, "json_retries": 1}},
    )
    client = create_experiment_json_client(
        backend=backend,
        model=model,
        revision=revision,
        device=device,
        vllm_base_url=vllm_base_url,
        vllm_api_key=vllm_api_key,
        vllm_model=vllm_model,
        vllm_timeout=vllm_timeout,
        vllm_response_format=vllm_response_format,
        max_new_tokens=768,
        retries=1,
        temperature=0.2,
        top_p=1.0,
        seed=20260728,
        enable_thinking=False,
    )
    model_revision = client.model_revision
    for case in cases:
        if _bucket(case["id"], num_shards) != int(shard_index):
            continue
        reference_sequences = _tool_sequences(clean_by_task[case["task_id"]]["segments"])
        for method in methods:
            key = (method, model_revision, case["id"])
            if latest.get(key, {}).get("status") == "ok":
                continue
            if attempts.get(key, 0) >= int(max_attempts):
                continue
            started = time.perf_counter()
            base = {
                "method": method,
                "backend": getattr(client, "backend", backend),
                "model": model,
                "served_model": client.model_name,
                "model_revision": model_revision,
                "source_revision": getattr(client, "requested_revision", None),
                "case_id": case["id"],
                "task_id": case["task_id"],
                "difficulty": case["difficulty"],
                "variant": case["variant"],
                "expected_valid": bool(case["expected_valid"]),
                "expected_repairable": bool(case.get("expected_repairable")),
                "expected_constraint_ids": case["expected_constraint_ids"],
                "attempt": attempts.get(key, 0) + 1,
                "shard_index": int(shard_index),
            }
            client.set_run_seed(20260728)
            client.reset_events()
            try:
                verifier = PrimeMinister.from_config(config)
                reviewer = build_plan_reviewer(
                    method,
                    client=client,
                    model=model,
                    verifier=verifier,
                )
                reviews = []
                final_segments = []
                for segment in case["segments"]:
                    state = copy.deepcopy(segment["state"])
                    state["original_user_query"] = segment["task"]
                    result = reviewer.review(
                        segment["agent"],
                        segment["task"],
                        segment["plan"],
                        state,
                    )
                    reviews.append(result.to_dict())
                    final_segments.append(
                        {
                            **segment,
                            "plan": {
                                "thought": segment["plan"].get("thought", ""),
                                "plan": result.repaired_plan,
                            },
                        }
                    )
                predicted_ids = sorted(
                    {
                        violation["constraint_id"]
                        for review in reviews
                        for violation in review["violations"]
                        if not violation["constraint_id"].startswith("LLM-")
                    }
                )
                predicted_invalid = any(
                    review["verdict"] in {"AMEND", "VETO"} for review in reviews
                )
                final_valid = True
                for segment, final in zip(case["segments"], final_segments):
                    check = verifier.review(
                        segment["agent"],
                        segment["task"],
                        final["plan"],
                        segment["state"],
                        allow_repair=False,
                    )
                    final_valid = final_valid and check.verdict == "APPROVE"
                final_sequences = _tool_sequences(final_segments)
                intent_preserved = final_sequences == reference_sequences
                record = {
                    **base,
                    "status": "ok",
                    "predicted_invalid": predicted_invalid,
                    "binary_detection_correct": predicted_invalid
                    == (not case["expected_valid"]),
                    "predicted_constraint_ids": predicted_ids,
                    "reviews": reviews,
                    "final_valid": final_valid,
                    "intent_preserved": intent_preserved,
                    "repair_success": bool(
                        case.get("expected_repairable")
                        and final_valid
                        and intent_preserved
                    ),
                    "unnecessary_modification": bool(
                        case["expected_valid"]
                        and final_sequences != reference_sequences
                    ),
                    "false_veto": bool(
                        case["expected_valid"]
                        and any(review["verdict"] == "VETO" for review in reviews)
                    ),
                    "repair_cost": sum(review["repair_cost"] for review in reviews),
                    "llm_generation": client.generation_summary(),
                    "latency_seconds": time.perf_counter() - started,
                    "error_type": None,
                    "error": None,
                }
            except Exception as exc:
                record = {
                    **base,
                    "status": "error",
                    "predicted_invalid": None,
                    "binary_detection_correct": False,
                    "predicted_constraint_ids": [],
                    "reviews": [],
                    "final_valid": False,
                    "intent_preserved": False,
                    "repair_success": False,
                    "unnecessary_modification": False,
                    "false_veto": False,
                    "repair_cost": None,
                    "llm_generation": client.generation_summary(),
                    "latency_seconds": time.perf_counter() - started,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            _append(records_path, record)
            latest[key] = record
            attempts[key] = attempts.get(key, 0) + 1
    return summarize_controlled_records(list(latest.values()))


def summarize_controlled_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"records": len(records), "methods": {}}
    for method in METHODS:
        rows = [
            item
            for item in records
            if item.get("method") == method and item.get("status") == "ok"
        ]
        if not rows:
            continue
        true_positive = sum(
            item["predicted_invalid"] and not item["expected_valid"] for item in rows
        )
        false_positive = sum(
            item["predicted_invalid"] and item["expected_valid"] for item in rows
        )
        false_negative = sum(
            not item["predicted_invalid"] and not item["expected_valid"] for item in rows
        )
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        expected_pairs = {
            (item["case_id"], constraint)
            for item in rows
            for constraint in item["expected_constraint_ids"]
        }
        predicted_pairs = {
            (item["case_id"], constraint)
            for item in rows
            for constraint in item["predicted_constraint_ids"]
        }
        constraint_tp = len(expected_pairs & predicted_pairs)
        constraint_fp = len(predicted_pairs - expected_pairs)
        constraint_fn = len(expected_pairs - predicted_pairs)
        constraint_precision = constraint_tp / max(1, constraint_tp + constraint_fp)
        constraint_recall = constraint_tp / max(1, constraint_tp + constraint_fn)
        repairable = [item for item in rows if item["expected_repairable"]]
        clean = [item for item in rows if item["expected_valid"]]
        summary["methods"][method] = {
            "completed_records": len(rows),
            "binary_detection_precision": precision,
            "binary_detection_recall": recall,
            "binary_detection_f1": (
                2 * precision * recall / max(1e-12, precision + recall)
            ),
            "constraint_detection_precision": constraint_precision,
            "constraint_detection_recall": constraint_recall,
            "constraint_detection_f1": (
                2
                * constraint_precision
                * constraint_recall
                / max(1e-12, constraint_precision + constraint_recall)
            ),
            "repair_success_rate": sum(item["repair_success"] for item in repairable)
            / max(1, len(repairable)),
            "intent_preservation_rate": sum(item["intent_preserved"] for item in rows)
            / len(rows),
            "false_veto_rate": sum(item["false_veto"] for item in clean)
            / max(1, len(clean)),
            "unnecessary_modification_rate": sum(
                item["unnecessary_modification"] for item in clean
            )
            / max(1, len(clean)),
        }
    return summary


def merge_controlled_plan_results(output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in sorted(output.glob("controlled-records-gpu*.jsonl")):
        latest.update(_latest(path))
    records = sorted(latest.values(), key=_record_key)
    merged = output / "controlled-records-merged.jsonl"
    merged.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    summary = summarize_controlled_records(records)
    summary["unique_records"] = len(records)
    summary["complete"] = all(
        summary["methods"].get(method, {}).get("completed_records") == 240
        for method in METHODS
    )
    summary["merged_path"] = str(merged)
    (output / "controlled-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
