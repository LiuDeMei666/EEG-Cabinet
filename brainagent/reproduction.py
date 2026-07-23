from __future__ import annotations

import csv
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .agent import BrainAgent
from .benchmark import evaluate_result
from .config import api_key_from_config, load_config
from .llm import OpenAIJSONClient, TransformersJSONClient
from .rag import TwoStageRAG
from .schemas import sanitize


PAPER_REFERENCE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "paper_reported_deepseek_v3_2.json"
)


@dataclass(frozen=True)
class ModelExperiment:
    label: str
    supervisor_model: str
    subagent_model: str
    subagent_backend: str = "openai"


def default_experiments() -> list[ModelExperiment]:
    return [
        ModelExperiment(
            label="deepseek-v4-pro__deepseek-v4-flash",
            supervisor_model="deepseek-v4-pro",
            subagent_model="deepseek-v4-flash",
        ),
        ModelExperiment(
            label="deepseek-v4-pro__deepseek-r1-distill-qwen-7b",
            supervisor_model="deepseek-v4-pro",
            subagent_model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            subagent_backend="transformers",
        ),
    ]


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _query_for(case: dict[str, Any], subject: dict[str, Any], eeg_name: str) -> str:
    variants = case.get("query_by_dataset", {})
    query = variants.get(subject["dataset"], case["query"])
    return query.replace("file_name", eeg_name).replace("sub023.edf", eeg_name)


def _record_key(record: dict[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(record["experiment"]),
        str(record["case_id"]),
        str(record["subject_id"]),
        int(record["repeat"]),
    )


def _latest_records(path: Path) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    latest = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        latest[_record_key(record)] = record
    return latest


def _append_jsonl(path: Path, record: dict[str, Any], lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(sanitize(record), ensure_ascii=False) + "\n")


def _make_agent_factory(
    base_config: dict[str, Any],
    experiment: ModelExperiment,
    output_dir: Path,
) -> tuple[Callable[[], BrainAgent], int]:
    config = json.loads(json.dumps(base_config))
    config["llm"]["supervisor_model"] = experiment.supervisor_model
    config["llm"]["subagent_model"] = experiment.subagent_model
    config["runtime"]["runs_dir"] = str((output_dir / "runs" / experiment.label).resolve())
    official = OpenAIJSONClient(
        api_key=api_key_from_config(config),
        base_url=config["llm"]["base_url"],
        timeout=int(config["llm"].get("timeout_seconds", 120)),
        retries=int(config["llm"].get("json_retries", 2)),
        user_agent=str(config["llm"].get("user_agent", "BrainAgent/1.0")),
    )
    rag = TwoStageRAG(config)
    if experiment.subagent_backend == "transformers":
        local = TransformersJSONClient(
            experiment.subagent_model,
            device=str(config.get("local_model", {}).get("device", "cuda:0")),
            max_new_tokens=int(config.get("local_model", {}).get("max_new_tokens", 768)),
            retries=int(config["llm"].get("json_retries", 2)),
        )

        def factory() -> BrainAgent:
            return BrainAgent(
                config,
                llm_client=official,
                supervisor_llm_client=official,
                subagent_llm_client=local,
                rag=rag,
            )

        return factory, 1

    def factory() -> BrainAgent:
        return BrainAgent(config, llm_client=official, rag=rag)

    return factory, 0


def _run_one(
    factory: Callable[[], BrainAgent],
    experiment: ModelExperiment,
    case: dict[str, Any],
    subject: dict[str, Any],
    repeat: int,
    data_root: Path,
) -> dict[str, Any]:
    eeg = (data_root / subject["eeg"]).resolve()
    annotation = (data_root / subject["annotation"]).resolve()
    started = time.perf_counter()
    base = {
        "experiment": experiment.label,
        "supervisor_model": experiment.supervisor_model,
        "subagent_model": experiment.subagent_model,
        "subagent_backend": experiment.subagent_backend,
        "case_id": case["id"],
        "difficulty": case["difficulty"],
        "subject_id": subject["id"],
        "dataset": subject["dataset"],
        "repeat": repeat,
        "eeg_path": str(eeg),
        "annotation_path": str(annotation),
    }
    try:
        if not eeg.exists() or not annotation.exists():
            missing = [str(path) for path in (eeg, annotation) if not path.exists()]
            raise FileNotFoundError(f"Missing paper data: {missing}")
        query = _query_for(case, subject, eeg.name)
        agent = factory()
        result = agent.run(query, eeg, annotation)
        evaluation = evaluate_result(case, result)
        return {
            **base,
            "status": "ok",
            "query": query,
            "completed": evaluation["completed"],
            "routing_ok": evaluation["routing_ok"],
            "tools_ok": evaluation["tools_ok"],
            "order_ok": evaluation["order_ok"],
            "tool_call_efficiency": evaluation["tool_call_efficiency"],
            "required_tools": evaluation["required_tools"],
            "executed_tools": evaluation["executed_tools"],
            "latency_seconds": float(result["metrics"]["duration_seconds"]),
            "wall_seconds": time.perf_counter() - started,
            "run_id": result["run_id"],
            "result_path": str(
                Path(agent.config["runtime"]["runs_dir"]) / result["run_id"] / "result.json"
            ),
            "error_type": None,
            "error": None,
        }
    except Exception as exc:
        return {
            **base,
            "status": "error",
            "query": _query_for(case, subject, eeg.name),
            "completed": False,
            "routing_ok": False,
            "tools_ok": False,
            "order_ok": False,
            "tool_call_efficiency": 0.0,
            "required_tools": case["ground_truth"]["must_have_tools"],
            "executed_tools": [],
            "latency_seconds": time.perf_counter() - started,
            "wall_seconds": time.perf_counter() - started,
            "run_id": None,
            "result_path": None,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _metric(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else float("nan")


def aggregate(
    records: list[dict[str, Any]],
    run_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not records:
        return {"records": 0, "rows": []}
    frame = pd.DataFrame(records)
    repeat_rows = []
    levels = ["L1", "L2", "L3", "Overall"]
    for experiment, experiment_frame in frame.groupby("experiment", sort=False):
        for repeat, repeat_frame in experiment_frame.groupby("repeat", sort=True):
            for level in levels:
                selected = repeat_frame if level == "Overall" else repeat_frame[repeat_frame["difficulty"] == level]
                successful = selected[selected["completed"].astype(bool)]
                repeat_rows.append(
                    {
                        "experiment": experiment,
                        "repeat": int(repeat),
                        "level": level,
                        "cases": int(len(selected)),
                        "TCR": _metric(selected["completed"].astype(float)),
                        "R-ACC": _metric(selected["routing_ok"].astype(float)),
                        "TCE": _metric(successful["tool_call_efficiency"].astype(float)),
                        "Latency_min": _metric(successful["latency_seconds"].astype(float)) / 60.0,
                    }
                )
    repeat_frame = pd.DataFrame(repeat_rows)
    rows = []
    for (experiment, level), selected in repeat_frame.groupby(["experiment", "level"], sort=False):
        row: dict[str, Any] = {
            "experiment": experiment,
            "level": level,
            "repeat_count": int(selected["repeat"].nunique()),
            "case_executions": int(selected["cases"].sum()),
        }
        for metric in ("TCR", "R-ACC", "TCE", "Latency_min"):
            values = selected[metric].astype(float).to_numpy()
            finite = values[np.isfinite(values)]
            row[f"{metric}_mean"] = float(np.mean(finite)) if len(finite) else None
            row[f"{metric}_std"] = float(np.std(finite, ddof=0)) if len(finite) else None
        rows.append(row)
    return {
        "records": len(records),
        "protocol": {
            "tasks": 60,
            "subjects": 10,
            "repeats": 5,
            "expected_traces_per_experiment": 3000,
            "TCR": "successful end-to-end runs containing all required tools and correct routing",
            "R-ACC": "exact ground-truth agent-set dispatch accuracy",
            "TCE": "required tool count divided by total executed tools, averaged over successful runs",
            "Latency_min": "average end-to-end minutes over successful runs",
        },
        "run_selection": run_selection,
        "repeat_metrics": repeat_rows,
        "rows": rows,
    }


def _write_outputs(output_dir: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_dir / "records.csv", index=False)
    rows = summary["rows"]
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "metrics.json").write_text(
        json.dumps(sanitize(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    reference = _read_json(PAPER_REFERENCE_PATH)
    (output_dir / "paper_reference_metrics.json").write_text(
        json.dumps(reference, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    reference_rows = [
        {"model": reference["model"], "level": level, **values}
        for level, values in reference["levels"].items()
    ]
    pd.DataFrame(reference_rows).to_csv(
        output_dir / "paper_reference_metrics.csv", index=False
    )
    lines = [
        "# BrainAgent DeepSeek reproduction metrics",
        "",
        (
            "Paper protocol: 60 tasks × 10 subjects × 5 repeats = "
            "3,000 traces per experiment."
        ),
        (
            "This run: "
            f"{summary.get('run_selection', {}).get('tasks', 'n/a')} tasks × "
            f"{summary.get('run_selection', {}).get('subjects', 'n/a')} subjects × "
            f"{summary.get('run_selection', {}).get('repeats', 'n/a')} repeats."
        ),
        "",
        "| Experiment | Level | TCR | R-ACC | TCE | Latency (min) | Executions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def shown(name: str) -> str:
            mean = row.get(f"{name}_mean")
            std = row.get(f"{name}_std")
            if mean is None:
                return "n/a"
            return f"{mean:.3f}±{std:.3f}"

        lines.append(
            f"| {row['experiment']} | {row['level']} | {shown('TCR')} | "
            f"{shown('R-ACC')} | {shown('TCE')} | {shown('Latency_min')} | "
            f"{row['case_executions']} |"
        )
    lines.extend(
        [
            "",
            "## Paper-reported DeepSeek-v3.2 reference",
            "",
            "Reference only; the unreleased author task JSON and implementation prevent a like-for-like numerical claim.",
            "",
            "| Level | TCR | R-ACC | TCE | Latency (min) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in reference_rows:
        def reference_metric(name: str) -> str:
            mean = row.get(f"{name}_mean")
            std = row.get(f"{name}_std")
            if mean is None:
                return "n/a"
            return f"{mean:.3f}" if std is None else f"{mean:.3f}±{std:.3f}"

        latency = row.get("Latency_min")
        latency_text = f"{latency:.2f}" if latency is not None else "n/a"
        lines.append(
            f"| {row['level']} | {reference_metric('TCR')} | "
            f"{reference_metric('R-ACC')} | {reference_metric('TCE')} | "
            f"{latency_text} |"
        )
    (output_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_reproduction(
    config_path: str | Path,
    suite_path: str | Path,
    subjects_path: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    *,
    experiments: list[ModelExperiment] | None = None,
    repeats: int = 5,
    workers: int = 4,
    task_limit: int = 0,
    subject_limit: int = 0,
    task_ids: list[str] | None = None,
    subject_ids: list[str] | None = None,
    retry_errors: bool = True,
) -> dict[str, Any]:
    base_config = load_config(config_path)
    cases = _read_json(suite_path)
    subjects = _read_json(subjects_path)
    if task_ids:
        requested = set(task_ids)
        available = {case["id"] for case in cases}
        if missing := sorted(requested - available):
            raise ValueError(f"Unknown task IDs: {missing}")
        cases = [case for case in cases if case["id"] in requested]
    if subject_ids:
        requested = set(subject_ids)
        available = {subject["id"] for subject in subjects}
        if missing := sorted(requested - available):
            raise ValueError(f"Unknown subject IDs: {missing}")
        subjects = [subject for subject in subjects if subject["id"] in requested]
    if task_limit:
        cases = cases[:task_limit]
    if subject_limit:
        subjects = subjects[:subject_limit]
    experiments = experiments or default_experiments()
    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    latest = _latest_records(records_path)
    lock = threading.Lock()

    for experiment in experiments:
        factory, forced_workers = _make_agent_factory(base_config, experiment, output_dir)
        experiment_workers = forced_workers or max(1, int(workers))
        jobs = []
        for repeat in range(1, int(repeats) + 1):
            for subject in subjects:
                for case in cases:
                    key = (experiment.label, case["id"], subject["id"], repeat)
                    previous = latest.get(key)
                    if previous and (previous.get("status") == "ok" or not retry_errors):
                        continue
                    jobs.append((case, subject, repeat))

        if experiment_workers == 1:
            for case, subject, repeat in jobs:
                record = _run_one(factory, experiment, case, subject, repeat, data_root)
                latest[_record_key(record)] = record
                _append_jsonl(records_path, record, lock)
        else:
            with ThreadPoolExecutor(max_workers=experiment_workers) as pool:
                futures = {
                    pool.submit(
                        _run_one, factory, experiment, case, subject, repeat, data_root
                    ): (case["id"], subject["id"], repeat)
                    for case, subject, repeat in jobs
                }
                for future in as_completed(futures):
                    record = future.result()
                    latest[_record_key(record)] = record
                    _append_jsonl(records_path, record, lock)

    selected = [
        record
        for record in latest.values()
        if any(record["experiment"] == experiment.label for experiment in experiments)
    ]
    selected.sort(
        key=lambda item: (
            item["experiment"],
            int(item["repeat"]),
            item["subject_id"],
            item["difficulty"],
            item["case_id"],
        )
    )
    summary = aggregate(
        selected,
        run_selection={
            "tasks": len(cases),
            "subjects": len(subjects),
            "repeats": int(repeats),
            "experiments": [experiment.label for experiment in experiments],
            "expected_traces_per_experiment": len(cases) * len(subjects) * int(repeats),
        },
    )
    _write_outputs(output_dir, selected, summary)
    return summary
