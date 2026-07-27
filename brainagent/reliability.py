from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .verifier import PrimeMinister


def run_reliability_benchmark(
    verifier: PrimeMinister,
    suite_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    cases = _load_cases(suite_path)
    records: list[dict[str, Any]] = []
    true_positive = 0
    false_positive = 0
    false_negative = 0
    expected_amend = 0
    successful_repairs = 0
    expected_approve = 0
    unnecessary_modifications = 0
    false_vetoes = 0
    invalid_cases = 0
    unsafe_admissions = 0
    authorized_count = 0
    authorized_valid = 0

    for case in cases:
        result = verifier.review(
            case["agent"],
            case["task"],
            {"thought": "benchmark candidate", "plan": case["candidate_plan"]},
            case.get("initial_state", {}),
        )
        expected_ids = set(case["ground_truth"].get("constraint_ids", []))
        predicted_ids = {item.constraint_id for item in result.violations}
        true_positive += len(expected_ids & predicted_ids)
        false_positive += len(predicted_ids - expected_ids)
        false_negative += len(expected_ids - predicted_ids)
        expected_verdict = case["ground_truth"]["verdict"]
        after_matches = _matches_expected_after(
            result.repaired_plan,
            case["ground_truth"].get("expected_after", {}),
        )

        if expected_verdict == "AMEND":
            expected_amend += 1
            successful_repairs += int(
                result.verdict == "AMEND" and result.valid_after_repair and after_matches
            )
        if expected_verdict == "APPROVE":
            expected_approve += 1
            unnecessary_modifications += int(
                result.repaired_plan != result.original_plan
            )
            false_vetoes += int(result.verdict == "VETO")
        else:
            invalid_cases += 1
            unsafe_admissions += int(result.verdict == "APPROVE")
        if result.verdict in {"APPROVE", "AMEND"}:
            authorized_count += 1
            authorized_valid += int(result.valid_after_repair)

        records.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "expected_verdict": expected_verdict,
                "predicted_verdict": result.verdict,
                "verdict_correct": result.verdict == expected_verdict,
                "expected_constraint_ids": sorted(expected_ids),
                "predicted_constraint_ids": sorted(predicted_ids),
                "expected_after_matches": after_matches,
                "review": result.to_dict(),
            }
        )

    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-20, precision + recall)
    summary = {
        "suite": str(Path(suite_path).resolve()),
        "case_count": len(records),
        "verdict_accuracy": sum(item["verdict_correct"] for item in records)
        / max(1, len(records)),
        "constraint_detection_precision": precision,
        "constraint_detection_recall": recall,
        "constraint_detection_f1": f1,
        "repair_success_rate": successful_repairs / max(1, expected_amend),
        "unnecessary_modification_rate": unnecessary_modifications
        / max(1, expected_approve),
        "false_veto_rate": false_vetoes / max(1, expected_approve),
        "unsafe_admission_rate": unsafe_admissions / max(1, invalid_cases),
        "authorized_plan_validity_rate": authorized_valid / max(1, authorized_count),
        "mean_repair_cost": sum(item["review"]["repair_cost"] for item in records)
        / max(1, len(records)),
        "records": records,
    }
    if output_path:
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


def _load_cases(path: str | Path) -> list[dict[str, Any]]:
    value = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("Reliability benchmark must be a JSON list")
    required = {"case_id", "category", "agent", "task", "candidate_plan", "ground_truth"}
    for case in value:
        missing = required - set(case)
        if missing:
            raise ValueError(f"Benchmark case is missing fields {sorted(missing)}")
    return value


def _matches_expected_after(
    plan: list[dict[str, Any]],
    expected: dict[str, Any],
) -> bool:
    exact_tools = expected.get("exact_tool_order")
    if exact_tools is not None:
        actual_tools = [item.get("tool_name") for item in plan]
        if actual_tools != exact_tools:
            return False
    for requirement in expected.get("arguments", []):
        tool_name = requirement["tool"]
        occurrence = int(requirement.get("occurrence", 0))
        matches = [item for item in plan if item.get("tool_name") == tool_name]
        if len(matches) <= occurrence:
            return False
        actual = matches[occurrence].get("tool_args", {})
        for key, value in requirement.get("contains", {}).items():
            if actual.get(key) != value:
                return False
    for forbidden in expected.get("forbidden_tools", []):
        if any(item.get("tool_name") == forbidden for item in plan):
            return False
    return True
