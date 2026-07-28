from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


class SchemaError(ValueError):
    pass


AGENT_ALIASES = {
    "sleepagent": "SleepAgent",
    "sleep_agent": "SleepAgent",
    "sleep": "SleepAgent",
    "emotionagent": "EmotionAgent",
    "emotion_agent": "EmotionAgent",
    "emotion": "EmotionAgent",
}


def normalize_agent(value: str) -> str:
    key = re.sub(r"[\s-]+", "_", str(value).strip()).lower()
    normalized = AGENT_ALIASES.get(key)
    if not normalized:
        raise SchemaError(f"Unknown agent: {value}")
    return normalized


def extract_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str):
        raise SchemaError("Model output must be text")
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as initial_error:
        decoder = json.JSONDecoder()
        value = None
        for match in re.finditer(r"\{", cleaned):
            try:
                candidate, _ = decoder.raw_decode(cleaned, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                value = candidate
                break
        if value is None:
            if "{" not in cleaned:
                raise SchemaError("No JSON object found in model output")
            raise SchemaError(f"Invalid JSON: {initial_error}") from initial_error
    if not isinstance(value, dict):
        raise SchemaError("Expected a JSON object")
    return value


def validate_dispatch(value: dict[str, Any]) -> dict[str, Any]:
    needs_dispatch = value.get("needs_dispatch")
    if not isinstance(needs_dispatch, bool):
        raise SchemaError("needs_dispatch must be boolean")
    direct = value.get("direct_response")
    queue = value.get("task_queue", [])
    if needs_dispatch:
        if not isinstance(queue, list) or not queue:
            raise SchemaError("task_queue must be a non-empty list")
        normalized = []
        for item in queue:
            if not isinstance(item, dict):
                raise SchemaError("Each task_queue item must be an object")
            task = str(item.get("task_content", "")).strip()
            if not task:
                raise SchemaError("task_content cannot be empty")
            normalized.append(
                {"target_agent": normalize_agent(item.get("target_agent", "")), "task_content": task}
            )
        queue = normalized
        direct = None
    else:
        if not isinstance(direct, str) or not direct.strip():
            raise SchemaError("direct_response is required when needs_dispatch is false")
        queue = []
    return {
        "thought_process": str(value.get("thought_process", "")).strip(),
        "needs_dispatch": needs_dispatch,
        "direct_response": direct,
        "task_queue": queue,
    }


def validate_plan(value: dict[str, Any]) -> dict[str, Any]:
    plan = value.get("plan")
    if not isinstance(plan, list):
        raise SchemaError("plan must be a list")
    normalized = []
    for item in plan:
        if not isinstance(item, dict):
            raise SchemaError("Each plan item must be an object")
        name = str(item.get("tool_name", "")).strip()
        args = item.get("tool_args", {})
        if not name or not isinstance(args, dict):
            raise SchemaError("tool_name and object tool_args are required")
        normalized.append({"tool_name": name, "tool_args": args})
    return {"thought": str(value.get("thought", "")).strip(), "plan": normalized}


def validate_critic_decision(value: dict[str, Any]) -> dict[str, Any]:
    verdict = str(value.get("verdict", "")).strip().upper()
    if verdict not in {"APPROVE", "AMEND", "VETO"}:
        raise SchemaError("verdict must be APPROVE, AMEND, or VETO")
    normalized = validate_plan(
        {
            "thought": value.get("critique", ""),
            "plan": value.get("revised_plan", []),
        }
    )
    if verdict == "APPROVE" and "revised_plan" not in value:
        raise SchemaError("revised_plan is required even when the plan is approved")
    return {
        "verdict": verdict,
        "critique": str(value.get("critique", "")).strip(),
        "revised_plan": normalized["plan"],
    }


def validate_intent_coverage(value: dict[str, Any]) -> dict[str, Any]:
    covered = value.get("covered")
    if not isinstance(covered, bool):
        raise SchemaError("covered must be boolean")
    missing = value.get("missing_requirements", [])
    if not isinstance(missing, list) or not all(isinstance(item, str) for item in missing):
        raise SchemaError("missing_requirements must be a list of strings")
    confidence = value.get("confidence", 0.0)
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise SchemaError("confidence must be numeric")
    return {
        "covered": covered,
        "missing_requirements": [item.strip() for item in missing if item.strip()],
        "reason": str(value.get("reason", "")).strip(),
        "confidence": max(0.0, min(1.0, float(confidence))),
    }


def sanitize(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return sanitize(value.item())
    if isinstance(value, np.ndarray):
        if value.size <= 100:
            return sanitize(value.tolist())
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if is_dataclass(value):
        return sanitize(asdict(value))
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize(v) for v in value]
    return str(value)
