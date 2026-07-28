from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .config import load_config
from .llm import RuleBasedMockClient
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
