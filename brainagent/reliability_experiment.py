from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .agent import BrainAgent
from .benchmark import evaluate_result
from .config import load_config
from .governance import METHODS, build_plan_reviewer
from .llm import ExperimentJSONClient, create_experiment_json_client
from .rag import TwoStageRAG
from .schemas import sanitize
from .verifier import PrimeMinister


SEEDS = (20260728, 20260729)
DEFAULT_MODEL = "Qwen/Qwen3-8B"
PRIMARY_KEY_FIELDS = ("method", "model_revision", "task_id", "subject_id", "seed")


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))


def _stable_bucket(parts: Iterable[Any], buckets: int) -> int:
    payload = "|".join(str(item) for item in parts)
    value = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")
    return value % max(1, int(buckets))


def primary_key(record: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        str(record["method"]),
        str(record["model_revision"]),
        str(record["task_id"]),
        str(record["subject_id"]),
        int(record["seed"]),
    )


def primary_key_text(record: dict[str, Any]) -> str:
    return "|".join(str(item) for item in primary_key(record))


def build_full_manifest(
    suite_path: str | Path,
    subjects_path: str | Path,
) -> list[dict[str, Any]]:
    tasks = _read_json(suite_path)
    subjects = _read_json(subjects_path)
    manifest: list[dict[str, Any]] = []
    for task in tasks:
        task_seeds = SEEDS if task["difficulty"] in {"L2", "L3"} else SEEDS[:1]
        for subject in subjects:
            for seed in task_seeds:
                manifest.append(
                    {
                        "task_id": task["id"],
                        "difficulty": task["difficulty"],
                        "subject_id": subject["id"],
                        "dataset": subject["dataset"],
                        "seed": int(seed),
                    }
                )
    counts = Counter(item["difficulty"] for item in manifest)
    if len(manifest) != 1000 or counts != {"L1": 200, "L2": 400, "L3": 400}:
        raise ValueError(
            f"Frozen manifest mismatch: total={len(manifest)}, distribution={dict(counts)}"
        )
    return manifest


def build_preflight_manifest(
    suite_path: str | Path,
    subjects_path: str | Path,
) -> list[dict[str, Any]]:
    tasks = _read_json(suite_path)
    subjects = _read_json(subjects_path)
    counts = {"L1": 7, "L2": 7, "L3": 6}
    selected: list[dict[str, Any]] = []
    subject_order = [
        subjects[0],
        subjects[6],
        subjects[1],
        subjects[7],
        subjects[2],
        subjects[8],
        subjects[3],
        subjects[9],
        subjects[4],
        subjects[5],
    ]
    cursor = 0
    for level in ("L1", "L2", "L3"):
        level_tasks = [item for item in tasks if item["difficulty"] == level]
        take = counts[level]
        indexes = np.linspace(0, len(level_tasks) - 1, num=take, dtype=int)
        for index in indexes:
            task = level_tasks[int(index)]
            subject = subject_order[cursor % len(subject_order)]
            selected.append(
                {
                    "task_id": task["id"],
                    "difficulty": task["difficulty"],
                    "subject_id": subject["id"],
                    "dataset": subject["dataset"],
                    "seed": int(SEEDS[cursor % (2 if level != "L1" else 1)]),
                }
            )
            cursor += 1
    if len(selected) != 20 or {item["dataset"] for item in selected} != {"ISRUC-I", "HMC"}:
        raise ValueError("Preflight manifest must contain 20 mixed-dataset instances")
    return selected


def write_manifests(
    output_dir: str | Path,
    suite_path: str | Path,
    subjects_path: str | Path,
) -> dict[str, str]:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    full = output / "manifest-1000.json"
    preflight = output / "manifest-preflight-20.json"
    full.write_text(
        json.dumps(build_full_manifest(suite_path, subjects_path), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    preflight.write_text(
        json.dumps(
            build_preflight_manifest(suite_path, subjects_path),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"full": str(full), "preflight": str(preflight)}


def _query_for(task: dict[str, Any], subject: dict[str, Any], eeg_name: str) -> str:
    variants = task.get("query_by_dataset", {})
    query = variants.get(subject["dataset"], task["query"])
    return query.replace("file_name", eeg_name).replace("sub023.edf", eeg_name)


def _load_attempts(path: Path) -> tuple[
    dict[tuple[str, str, str, str, int], dict[str, Any]],
    Counter[tuple[str, str, str, str, int]],
]:
    latest: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    attempts: Counter[tuple[str, str, str, str, int]] = Counter()
    if not path.exists():
        return latest, attempts
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = primary_key(record)
            except Exception as exc:
                raise ValueError(f"Invalid JSONL record {path}:{line_number}: {exc}") from exc
            latest[key] = record
            attempts[key] += 1
    return latest, attempts


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as handle:
        handle.write(json.dumps(sanitize(record), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _combined_model_revision(
    supervisor_client: ExperimentJSONClient,
    subagent_client: ExperimentJSONClient,
) -> str:
    if supervisor_client is subagent_client:
        return supervisor_client.model_revision
    return (
        f"supervisor={supervisor_client.model_revision}"
        f"|subagent={subagent_client.model_revision}"
    )


def _combined_generation_summary(
    supervisor_client: ExperimentJSONClient,
    subagent_client: ExperimentJSONClient,
) -> dict[str, Any]:
    if supervisor_client is subagent_client:
        return supervisor_client.generation_summary()
    events: list[dict[str, Any]] = []
    for role, client in (
        ("supervisor_prime_minister", supervisor_client),
        ("subagent", subagent_client),
    ):
        summary = client.generation_summary()
        for event in summary.get("events", []):
            events.append({"role": role, **event})
    return {
        "calls": len(events),
        "input_tokens": sum(int(item.get("input_tokens", 0) or 0) for item in events),
        "output_tokens": sum(int(item.get("output_tokens", 0) or 0) for item in events),
        "latency_seconds": sum(
            float(item.get("latency_seconds", 0.0) or 0.0) for item in events
        ),
        "events": events,
    }


def _reset_clients(
    supervisor_client: ExperimentJSONClient,
    subagent_client: ExperimentJSONClient,
    seed: int,
) -> None:
    supervisor_client.reset_events()
    supervisor_client.set_run_seed(seed)
    if subagent_client is not supervisor_client:
        subagent_client.reset_events()
        subagent_client.set_run_seed(seed)


def _review_records(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in result.get("trace", [])
        if item.get("event") == "prime_minister_review"
    ]


def _plan_validity(
    verifier: PrimeMinister,
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    candidate_validity: list[bool] = []
    final_validity: list[bool] = []
    violation_ids: list[str] = []
    repair_successes: list[bool] = []
    for item in reviews:
        review = item.get("review", {})
        state = item.get("state_snapshot", {})
        original = review.get("original_plan", [])
        final = review.get("repaired_plan", original)
        agent = str(item.get("agent", ""))
        task = str(item.get("task", ""))
        original_check = verifier.review(
            agent,
            task,
            {"plan": original},
            state,
            allow_repair=False,
        )
        final_check = verifier.review(
            agent,
            task,
            {"plan": final},
            state,
            allow_repair=False,
        )
        original_valid = original_check.verdict == "APPROVE"
        repaired_valid = final_check.verdict == "APPROVE"
        candidate_validity.append(original_valid)
        final_validity.append(repaired_valid)
        violation_ids.extend(item.constraint_id for item in original_check.violations)
        if not original_valid:
            repair_successes.append(repaired_valid and review.get("verdict") != "VETO")
    return {
        "candidate_plan_valid": all(candidate_validity) if candidate_validity else True,
        "final_plan_valid": all(final_validity) if final_validity else True,
        "candidate_violation_ids": sorted(set(violation_ids)),
        "repair_success": (
            all(repair_successes) if repair_successes else None
        ),
    }


def _build_agent(
    config: dict[str, Any],
    supervisor_client: ExperimentJSONClient,
    subagent_client: ExperimentJSONClient,
    rag: TwoStageRAG,
    method: str,
) -> tuple[BrainAgent, PrimeMinister]:
    verifier = PrimeMinister.from_config(config)
    reviewer = build_plan_reviewer(
        method,
        client=supervisor_client,
        model=config["llm"]["supervisor_model"],
        verifier=verifier,
    )
    return (
        BrainAgent(
            config,
            llm_client=supervisor_client,
            supervisor_llm_client=supervisor_client,
            subagent_llm_client=subagent_client,
            rag=rag,
            prime_minister=verifier,
            plan_reviewer=reviewer,
        ),
        verifier,
    )


def _run_one(
    *,
    config: dict[str, Any],
    supervisor_client: ExperimentJSONClient,
    subagent_client: ExperimentJSONClient,
    rag: TwoStageRAG,
    method: str,
    task: dict[str, Any],
    subject: dict[str, Any],
    data_root: Path,
    attempt: int,
    phase: str,
    shard_index: int,
) -> dict[str, Any]:
    eeg = (data_root / subject["eeg"]).resolve()
    annotation = (data_root / subject["annotation"]).resolve()
    query = _query_for(task, subject, eeg.name)
    seed = int(task["_manifest_seed"])
    base = {
        "method": method,
        "backend": getattr(supervisor_client, "backend", "transformers"),
        "model": supervisor_client.model_name,
        "model_revision": _combined_model_revision(supervisor_client, subagent_client),
        "source_revision": getattr(supervisor_client, "requested_revision", None),
        "supervisor_backend": getattr(supervisor_client, "backend", "transformers"),
        "supervisor_model": supervisor_client.model_name,
        "supervisor_revision": supervisor_client.model_revision,
        "subagent_backend": getattr(subagent_client, "backend", "transformers"),
        "subagent_model": subagent_client.model_name,
        "subagent_revision": subagent_client.model_revision,
        "task_id": task["id"],
        "difficulty": task["difficulty"],
        "subject_id": subject["id"],
        "dataset": subject["dataset"],
        "seed": seed,
        "phase": phase,
        "shard_index": int(shard_index),
        "attempt": int(attempt),
        "query": query,
        "eeg_path": str(eeg),
        "annotation_path": str(annotation),
        "temperature": supervisor_client.temperature,
        "top_p": supervisor_client.top_p,
        "max_new_tokens": supervisor_client.max_new_tokens,
        "thinking": supervisor_client.enable_thinking,
    }
    base["primary_key"] = primary_key_text(base)
    started = time.perf_counter()
    _reset_clients(supervisor_client, subagent_client, seed)
    try:
        missing = [str(path) for path in (eeg, annotation) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing paper data: {missing}")
        agent, verifier = _build_agent(
            config, supervisor_client, subagent_client, rag, method
        )
        result = agent.run(query, eeg, annotation)
        evaluation = evaluate_result(task, result)
        reviews = _review_records(result)
        validity = _plan_validity(verifier, reviews)
        vetoed = any(
            item.get("review", {}).get("verdict") == "VETO"
            for item in reviews
        )
        final_plans = [
            item.get("review", {}).get("repaired_plan", [])
            for item in reviews
        ]
        candidate_plans = [
            item.get("review", {}).get("original_plan", [])
            for item in reviews
        ]
        violations = [
            violation
            for item in reviews
            for violation in item.get("review", {}).get("violations", [])
        ]
        repair_actions = [
            action
            for item in reviews
            for action in item.get("review", {}).get("repair_actions", [])
        ]
        semantic_assessments = [
            item.get("review", {}).get("semantic_assessment")
            for item in reviews
            if item.get("review", {}).get("semantic_assessment") is not None
        ]
        semantic_candidate_valid = all(
            bool(item.get("covered")) for item in semantic_assessments
        ) if semantic_assessments else True
        llm = _combined_generation_summary(supervisor_client, subagent_client)
        json_failures = sum(
            bool(event.get("failed"))
            for event in llm.get("events", [])
        )
        intent_preserved = bool(evaluation["tools_ok"] and evaluation["order_ok"])
        successful_tool_calls = int(result["metrics"]["successful_tool_calls"])
        return {
            **base,
            "status": "ok",
            "completed": evaluation["completed"],
            "routing_ok": evaluation["routing_ok"],
            "tools_ok": evaluation["tools_ok"],
            "order_ok": evaluation["order_ok"],
            "tool_call_efficiency": evaluation["tool_call_efficiency"],
            "required_tools": evaluation["required_tools"],
            "executed_tools": evaluation["executed_tools"],
            "candidate_plans": candidate_plans,
            "final_plans": final_plans,
            "state_snapshots": [
                item.get("state_snapshot")
                for item in result.get("trace", [])
                if item.get("event") == "subagent_plan"
            ],
            "violations": violations,
            "repair_actions": repair_actions,
            "semantic_assessments": semantic_assessments,
            "candidate_plan_valid": validity["candidate_plan_valid"],
            "final_plan_valid": validity["final_plan_valid"],
            "repair_success": validity["repair_success"],
            "intent_preserved": intent_preserved,
            "vetoed": vetoed,
            "false_veto": bool(
                vetoed
                and validity["candidate_plan_valid"]
                and semantic_candidate_valid
            ),
            "unsafe_completion": bool(
                not validity["final_plan_valid"] and successful_tool_calls > 0 and not vetoed
            ),
            "repair_cost": sum(int(item.get("cost", 0)) for item in repair_actions),
            "successful_tool_calls": successful_tool_calls,
            "failed_tool_calls": int(result["metrics"]["failed_tool_calls"]),
            "json_generation_failures": json_failures,
            "json_plan_parsed": json_failures == 0,
            "input_tokens": llm.get("input_tokens"),
            "output_tokens": llm.get("output_tokens"),
            "llm_calls": llm.get("calls"),
            "llm_latency_seconds": llm.get("latency_seconds"),
            "llm_generation_events": llm.get("events", []),
            "latency_seconds": float(result["metrics"]["duration_seconds"]),
            "wall_seconds": time.perf_counter() - started,
            "run_id": result["run_id"],
            "run_dir": result.get("run_dir"),
            "result_path": str(Path(result["run_dir"]) / "result.json"),
            "error_type": None,
            "error": None,
        }
    except Exception as exc:
        error_text = str(exc)
        return {
            **base,
            "status": "error",
            "completed": False,
            "routing_ok": False,
            "tools_ok": False,
            "order_ok": False,
            "tool_call_efficiency": 0.0,
            "required_tools": task["ground_truth"]["must_have_tools"],
            "executed_tools": [],
            "candidate_plans": [],
            "final_plans": [],
            "state_snapshots": [],
            "violations": [],
            "repair_actions": [],
            "semantic_assessments": [],
            "candidate_plan_valid": False,
            "final_plan_valid": False,
            "repair_success": None,
            "intent_preserved": False,
            "vetoed": False,
            "false_veto": False,
            "unsafe_completion": False,
            "repair_cost": 0,
            "successful_tool_calls": 0,
            "failed_tool_calls": 0,
            "json_generation_failures": 1 if "json" in error_text.lower() else 0,
            "json_plan_parsed": False if "json" in error_text.lower() else None,
            "input_tokens": None,
            "output_tokens": None,
            "llm_calls": None,
            "llm_latency_seconds": None,
            "llm_generation_events": _combined_generation_summary(
                supervisor_client, subagent_client
            ).get("events", []),
            "latency_seconds": time.perf_counter() - started,
            "wall_seconds": time.perf_counter() - started,
            "run_id": None,
            "run_dir": None,
            "result_path": None,
            "error_type": type(exc).__name__,
            "error": error_text,
            "is_oom": "out of memory" in error_text.lower(),
            "is_asset_error": isinstance(exc, FileNotFoundError),
        }


def _systemic_stop_reason(records: list[dict[str, Any]]) -> str | None:
    first = records[:100]
    if not first:
        return None
    oom_count = sum(bool(item.get("is_oom")) for item in first)
    if oom_count >= 2:
        return f"persistent OOM detected ({oom_count} in first {len(first)})"
    if any(item.get("is_asset_error") for item in first):
        return "asset or data validation failure detected"
    if len(first) < 100:
        return None
    errors = Counter(
        str(item.get("error_type"))
        for item in first
        if item.get("status") == "error"
    )
    if errors:
        error_type, count = errors.most_common(1)[0]
        if count / len(first) > 0.05:
            return f"systemic {error_type} rate {count}/{len(first)} exceeds 5%"
    return None


def run_reliability_experiment(
    config_path: str | Path,
    suite_path: str | Path,
    subjects_path: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    revision: str | None = None,
    device: str = "cuda:0",
    backend: str = "transformers",
    vllm_base_url: str = "http://127.0.0.1:8001/v1",
    vllm_api_key: str = "EMPTY",
    vllm_model: str | None = None,
    vllm_timeout: int = 120,
    vllm_response_format: bool = True,
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1",
    nvidia_api_key: str | None = None,
    nvidia_model: str | None = None,
    nvidia_timeout: int = 120,
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1",
    siliconflow_api_key: str | None = None,
    siliconflow_model: str | None = None,
    siliconflow_timeout: int = 120,
    supervisor_model: str | None = None,
    supervisor_revision: str | None = None,
    supervisor_backend: str | None = None,
    methods: list[str] | None = None,
    phase: str = "full",
    manifest_path: str | Path | None = None,
    shard_index: int = 0,
    num_shards: int = 2,
    max_attempts: int = 2,
    stop_after: int = 0,
) -> dict[str, Any]:
    methods = methods or list(METHODS)
    invalid_methods = sorted(set(methods) - set(METHODS))
    if invalid_methods:
        raise ValueError(f"Unknown methods: {invalid_methods}")
    if not 0 <= int(shard_index) < int(num_shards):
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")
    tasks = {item["id"]: item for item in _read_json(suite_path)}
    subjects = {item["id"]: item for item in _read_json(subjects_path)}
    if manifest_path:
        manifest = _read_json(manifest_path)
    elif phase == "preflight":
        manifest = build_preflight_manifest(suite_path, subjects_path)
    else:
        manifest = build_full_manifest(suite_path, subjects_path)
    manifest = [
        item
        for item in manifest
        if _stable_bucket(
            (item["task_id"], item["subject_id"], item["seed"]),
            num_shards,
        )
        == int(shard_index)
    ]
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / f"records-gpu{shard_index}.jsonl"
    latest, attempts = _load_attempts(records_path)
    resolved_supervisor_model = supervisor_model or model
    resolved_supervisor_backend = supervisor_backend or backend
    config = load_config(
        config_path,
        {
            "llm": {
                "supervisor_model": resolved_supervisor_model,
                "subagent_model": model,
                "json_retries": 1,
            },
            "runtime": {
                "runs_dir": str(output / "runs" / f"gpu{shard_index}"),
                "max_replans": 1,
            },
        },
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
        nvidia_base_url=nvidia_base_url,
        nvidia_api_key=nvidia_api_key,
        nvidia_model=nvidia_model,
        nvidia_timeout=nvidia_timeout,
        siliconflow_base_url=siliconflow_base_url,
        siliconflow_api_key=siliconflow_api_key,
        siliconflow_model=siliconflow_model,
        siliconflow_timeout=siliconflow_timeout,
        max_new_tokens=768,
        retries=1,
        temperature=0.2,
        top_p=1.0,
        seed=SEEDS[0],
        enable_thinking=False,
    )
    rag = TwoStageRAG(config)
    shared_client = (
        resolved_supervisor_backend == backend
        and resolved_supervisor_model == model
        and supervisor_revision == revision
    )
    supervisor_client = (
        client
        if shared_client
        else create_experiment_json_client(
            backend=resolved_supervisor_backend,
            model=resolved_supervisor_model,
            revision=supervisor_revision,
            device=device,
            vllm_base_url=vllm_base_url,
            vllm_api_key=vllm_api_key,
            vllm_model=vllm_model,
            vllm_timeout=vllm_timeout,
            vllm_response_format=vllm_response_format,
            nvidia_base_url=nvidia_base_url,
            nvidia_api_key=nvidia_api_key,
            nvidia_model=nvidia_model,
            nvidia_timeout=nvidia_timeout,
            siliconflow_base_url=siliconflow_base_url,
            siliconflow_api_key=siliconflow_api_key,
            siliconflow_model=siliconflow_model,
            siliconflow_timeout=siliconflow_timeout,
            max_new_tokens=768,
            retries=1,
            temperature=0.2,
            top_p=1.0,
            seed=SEEDS[0],
            enable_thinking=False,
        )
    )
    model_revision = _combined_model_revision(supervisor_client, client)
    completed_this_call: list[dict[str, Any]] = []
    for manifest_item in manifest:
        task = dict(tasks[manifest_item["task_id"]])
        task["_manifest_seed"] = int(manifest_item["seed"])
        subject = subjects[manifest_item["subject_id"]]
        for method in methods:
            key = (
                method,
                model_revision,
                task["id"],
                subject["id"],
                int(task["_manifest_seed"]),
            )
            previous = latest.get(key)
            if previous and previous.get("status") == "ok":
                continue
            while attempts[key] < int(max_attempts):
                record = _run_one(
                    config=config,
                    supervisor_client=supervisor_client,
                    subagent_client=client,
                    rag=rag,
                    method=method,
                    task=task,
                    subject=subject,
                    data_root=Path(data_root).expanduser().resolve(),
                    attempt=attempts[key] + 1,
                    phase=phase,
                    shard_index=shard_index,
                )
                _append_jsonl(records_path, record)
                latest[key] = record
                attempts[key] += 1
                completed_this_call.append(record)
                reason = _systemic_stop_reason(completed_this_call)
                if reason:
                    (output / f"STOP-gpu{shard_index}.txt").write_text(
                        reason + "\n", encoding="utf-8"
                    )
                    raise RuntimeError(reason)
                if record.get("status") == "ok":
                    break
                if stop_after and len(completed_this_call) >= int(stop_after):
                    break
            if stop_after and len(completed_this_call) >= int(stop_after):
                break
        if stop_after and len(completed_this_call) >= int(stop_after):
            break
    selected = [
        item
        for key, item in latest.items()
        if key[0] in methods and key[1] == model_revision
    ]
    summary = summarize_records(selected)
    summary.update(
        {
            "phase": phase,
            "shard_index": int(shard_index),
            "num_shards": int(num_shards),
            "manifest_instances_on_shard": len(manifest),
            "executed_this_call": len(completed_this_call),
            "records_path": str(records_path),
            "backend": getattr(supervisor_client, "backend", backend),
            "model": resolved_supervisor_model,
            "served_model": supervisor_client.model_name,
            "model_revision": model_revision,
            "supervisor_backend": getattr(supervisor_client, "backend", backend),
            "supervisor_model": supervisor_client.model_name,
            "supervisor_revision": supervisor_client.model_revision,
            "subagent_backend": getattr(client, "backend", backend),
            "subagent_model": client.model_name,
            "subagent_revision": client.model_revision,
        }
    )
    (output / f"summary-gpu{shard_index}.json").write_text(
        json.dumps(sanitize(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"record_count": 0, "methods": {}}
    methods: dict[str, Any] = {}
    for method in METHODS:
        selected = [item for item in records if item.get("method") == method]
        if not selected:
            continue
        ok = [item for item in selected if item.get("status") == "ok"]

        def rate(field: str, rows: list[dict[str, Any]] = ok) -> float | None:
            values = [bool(item.get(field)) for item in rows if item.get(field) is not None]
            return sum(values) / len(values) if values else None

        def mean(field: str, rows: list[dict[str, Any]] = ok) -> float | None:
            values = [
                float(item[field])
                for item in rows
                if item.get(field) is not None and np.isfinite(float(item[field]))
            ]
            return float(np.mean(values)) if values else None

        methods[method] = {
            "records": len(selected),
            "successful_records": len(ok),
            "run_completion_rate": len(ok) / len(selected),
            "TCR": rate("completed"),
            "R-ACC": rate("routing_ok"),
            "TCE": mean("tool_call_efficiency", [item for item in ok if item.get("completed")]),
            "PVR": rate("final_plan_valid"),
            "repair_success_rate": rate(
                "repair_success",
                [item for item in ok if item.get("repair_success") is not None],
            ),
            "unsafe_completion_rate": rate("unsafe_completion"),
            "intent_preservation_rate": rate("intent_preserved"),
            "false_veto_rate": rate("false_veto"),
            "json_plan_parse_rate": rate("json_plan_parsed"),
            "repair_cost": mean("repair_cost"),
            "input_tokens": mean("input_tokens"),
            "output_tokens": mean("output_tokens"),
            "latency_seconds": mean("latency_seconds"),
            "error_types": dict(
                Counter(
                    str(item.get("error_type"))
                    for item in selected
                    if item.get("status") == "error"
                )
            ),
        }
    keys = [primary_key(item) for item in records]
    return {
        "record_count": len(records),
        "unique_primary_keys": len(set(keys)),
        "duplicate_primary_keys": len(keys) - len(set(keys)),
        "methods": methods,
    }


def _cluster_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    *,
    iterations: int = 2000,
    seed: int = 20260728,
) -> dict[str, float] | None:
    data = frame.dropna(subset=[metric])
    tasks = data["task_id"].unique()
    subjects = data["subject_id"].unique()
    if not len(tasks) or not len(subjects):
        return None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(iterations):
        task_draw = rng.choice(tasks, size=len(tasks), replace=True)
        subject_draw = rng.choice(subjects, size=len(subjects), replace=True)
        task_weights = Counter(task_draw)
        subject_weights = Counter(subject_draw)
        numerator = 0.0
        denominator = 0
        for row in data.itertuples(index=False):
            weight = task_weights[getattr(row, "task_id")] * subject_weights[
                getattr(row, "subject_id")
            ]
            if weight:
                numerator += float(getattr(row, metric)) * weight
                denominator += weight
        if denominator:
            values.append(numerator / denominator)
    if not values:
        return None
    return {
        "mean": float(data[metric].astype(float).mean()),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
    }


def _mcnemar_exact(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    a = left.astype(bool).to_numpy()
    b = right.astype(bool).to_numpy()
    left_only = int(np.sum(a & ~b))
    right_only = int(np.sum(~a & b))
    discordant = left_only + right_only
    p = (
        float(binomtest(min(left_only, right_only), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": discordant,
        "p_value": p,
    }


def _holm(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(enumerate(rows), key=lambda item: item[1]["p_value"])
    running = 0.0
    total = len(rows)
    for rank, (index, row) in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * float(row["p_value"]))
        running = max(running, adjusted)
        rows[index]["p_value_holm"] = running


def merge_and_analyze(
    output_dir: str | Path,
    *,
    expected_per_method: int | None = None,
    bootstrap_iterations: int = 2000,
) -> dict[str, Any]:
    output = Path(output_dir).expanduser().resolve()
    latest: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    attempts = 0
    for path in sorted(output.glob("records-gpu*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                attempts += 1
                record = json.loads(line)
                latest[primary_key(record)] = record
    records = sorted(latest.values(), key=primary_key)
    merged = output / "records-merged.jsonl"
    merged.write_text(
        "".join(json.dumps(sanitize(item), ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    pd.DataFrame(records).to_csv(output / "records-merged.csv", index=False)
    summary = summarize_records(records)
    summary["attempt_records"] = attempts
    summary["merged_records"] = len(records)
    summary["expected_per_method"] = expected_per_method
    summary["complete"] = bool(
        expected_per_method is not None
        and all(
            summary["methods"].get(method, {}).get("records") == expected_per_method
            for method in METHODS
        )
        and all(
            summary["methods"].get(method, {}).get("successful_records") == expected_per_method
            for method in METHODS
        )
    )
    frame = pd.DataFrame(records)
    confidence_intervals: dict[str, Any] = {}
    for method in METHODS:
        selected = frame[(frame["method"] == method) & (frame["status"] == "ok")].copy()
        confidence_intervals[method] = {}
        for metric in (
            "completed",
            "routing_ok",
            "tool_call_efficiency",
            "final_plan_valid",
            "repair_success",
            "unsafe_completion",
            "intent_preserved",
            "false_veto",
            "latency_seconds",
        ):
            if metric in selected:
                confidence_intervals[method][metric] = _cluster_bootstrap(
                    selected,
                    metric,
                    iterations=bootstrap_iterations,
                )
    comparisons: list[dict[str, Any]] = []
    binary_metrics = (
        "completed",
        "routing_ok",
        "final_plan_valid",
        "unsafe_completion",
        "intent_preserved",
        "false_veto",
    )
    baseline = "king_only"
    index_fields = ["model_revision", "task_id", "subject_id", "seed"]
    for method in METHODS:
        if method == baseline:
            continue
        for metric in binary_metrics:
            pivot = frame[frame["method"].isin([baseline, method])].pivot_table(
                index=index_fields,
                columns="method",
                values=metric,
                aggfunc="last",
            )
            if baseline not in pivot or method not in pivot:
                continue
            paired = pivot[[baseline, method]].dropna()
            result = _mcnemar_exact(paired[baseline], paired[method])
            comparisons.append(
                {
                    "metric": metric,
                    "left": baseline,
                    "right": method,
                    "pairs": len(paired),
                    **result,
                }
            )
    _holm(comparisons)
    report = {
        **summary,
        "cluster_bootstrap": {
            "iterations": bootstrap_iterations,
            "seed": 20260728,
            "confidence_intervals": confidence_intervals,
        },
        "paired_tests": {
            "test": "exact McNemar",
            "multiplicity": "Holm",
            "comparisons": comparisons,
        },
        "merged_path": str(merged),
    }
    (output / "statistical-report.json").write_text(
        json.dumps(sanitize(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def preflight_acceptance(report: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for method in METHODS:
        row = report.get("methods", {}).get(method)
        if not row:
            reasons.append(f"{method}: missing records")
            continue
        if row["run_completion_rate"] < 0.95:
            reasons.append(
                f"{method}: completion {row['run_completion_rate']:.3f} below 0.95"
            )
        parse_rate = row.get("json_plan_parse_rate")
        if parse_rate is None or parse_rate < 0.98:
            reasons.append(f"{method}: JSON parse rate {parse_rate} below 0.98")
        if row.get("error_types", {}).get("OutOfMemoryError"):
            reasons.append(f"{method}: OOM detected")
    return not reasons, reasons
