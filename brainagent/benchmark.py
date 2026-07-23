from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any

from .agent import BrainAgent
from .schemas import normalize_agent, sanitize


def _routing_matches(predicted: list[str], routing: list[list[str]]) -> bool:
    predicted_set = {normalize_agent(item) for item in predicted}
    groups = [[normalize_agent(item) for item in group] for group in routing]
    valid_sets = {frozenset(choice) for choice in product(*groups)}
    return frozenset(predicted_set) in valid_sets


def evaluate_result(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    predicted_agents = [item["target_agent"] for item in result["dispatch"]["task_queue"]]
    executed = [
        item["tool"]
        for item in result["trace"]
        if item.get("event") == "tool_end"
    ]
    failed = [
        item
        for item in result["trace"]
        if item.get("event") in {"tool_error", "subagent_error", "run_error"}
    ]
    required = case["ground_truth"]["must_have_tools"]
    routing_ok = _routing_matches(predicted_agents, case["ground_truth"]["routing"])
    tools_ok = all(name in executed for name in required)
    order = case.get("expected_tool_order", [])
    positions = [executed.index(name) for name in order if name in executed]
    order_ok = len(positions) == len(order) and positions == sorted(positions)
    completed = routing_ok and tools_ok and order_ok and not failed
    tce = len(set(required) & set(executed)) / max(1, len(executed))
    return {
        "id": case["id"],
        "difficulty": case["difficulty"],
        "completed": completed,
        "routing_ok": routing_ok,
        "tools_ok": tools_ok,
        "order_ok": order_ok,
        "required_tools": required,
        "executed_tools": executed,
        "tool_call_efficiency": tce,
        "run_id": result["run_id"],
    }


def run_suite(
    agent: BrainAgent,
    suite_path: str | Path,
    eeg_path: str | Path,
    annotation_path: str | Path | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    cases = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    if limit > 0:
        cases = cases[:limit]
    records = []
    actual_name = Path(eeg_path).name
    for case in cases:
        query = case["query"].replace("file_name", actual_name).replace("sub023.edf", actual_name)
        result = agent.run(query, eeg_path=eeg_path, annotation_path=annotation_path)
        records.append(evaluate_result(case, result))
    completed = [item for item in records if item["completed"]]
    summary = {
        "case_count": len(records),
        "task_completion_rate": len(completed) / max(1, len(records)),
        "routing_accuracy": sum(item["routing_ok"] for item in records) / max(1, len(records)),
        "tool_call_efficiency": (
            sum(item["tool_call_efficiency"] for item in completed) / max(1, len(completed))
        ),
        "cases": records,
    }
    output = Path(agent.config["runtime"]["runs_dir"]) / "benchmark_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sanitize(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(output.resolve())
    return summary
