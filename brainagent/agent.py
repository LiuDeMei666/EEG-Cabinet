from __future__ import annotations

import json
import math
import numbers
import time
from pathlib import Path
from typing import Any, Callable

from .config import api_key_from_config, load_config
from .governance import PlanReviewer
from .llm import JSONClient, OpenAIJSONClient
from .prompts import (
    subagent_plan_messages,
    subagent_report_messages,
    supervisor_dispatch_messages,
    supervisor_synthesis_messages,
)
from .rag import TwoStageRAG
from .registry import ToolError, registry
from .schemas import SchemaError, sanitize, validate_dispatch, validate_plan
from .state import SharedState
from .verifier import PrimeMinister

# Importing registers the paper's complete set of 20 tools.
from . import tools as _registered_tools  # noqa: F401,E402


class WorkflowVeto(RuntimeError):
    pass


def _validate_report(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("status") not in {"success", "error"}:
        raise SchemaError("status must be success or error")
    result = str(value.get("result", "")).strip()
    if not result:
        raise SchemaError("result cannot be empty")
    return {
        "status": value["status"],
        "agent": str(value.get("agent", "")),
        "task": str(value.get("task", "")),
        "result": result,
    }


def _validate_synthesis(value: dict[str, Any]) -> dict[str, Any]:
    response = str(value.get("response", "")).strip()
    if not response:
        raise SchemaError("response cannot be empty")
    return {"response": response}


def _number_summary(values: list[float]) -> dict[str, float | int]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0}
    return {
        "count": len(finite),
        "mean": sum(finite) / len(finite),
        "minimum": min(finite),
        "maximum": max(finite),
    }


def _compact_value(value: Any, depth: int = 0) -> Any:
    if depth >= 4:
        return "<omitted from LLM context; full value retained in trace>"
    if isinstance(value, dict):
        items = list(value.items())
        output = {
            str(key): _compact_value(item, depth + 1)
            for key, item in items[:16]
        }
        if len(items) > 16:
            output["_omitted_keys"] = len(items) - 16
        return output
    if isinstance(value, (list, tuple)):
        if len(value) > 12 and all(
            isinstance(item, numbers.Real) and not isinstance(item, bool)
            for item in value
        ):
            return {"numeric_summary": _number_summary([float(item) for item in value])}
        output = [_compact_value(item, depth + 1) for item in value[:12]]
        if len(value) > 12:
            output.append({"_omitted_items": len(value) - 12})
        return output
    if isinstance(value, str) and len(value) > 1200:
        return value[:1200] + "…"
    return sanitize(value)


def _channel_metric_summary(records: dict[str, Any]) -> dict[str, Any]:
    metrics: dict[str, list[float]] = {}
    for row in records.values():
        if not isinstance(row, dict):
            continue
        for name, value in row.items():
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                metrics.setdefault(str(name), []).append(float(value))
    return {
        "channel_count": len(records),
        "metrics_across_channels": {
            name: _number_summary(values) for name, values in list(metrics.items())[:24]
        },
    }


def _tool_result_for_llm(tool_name: str, result: Any) -> Any:
    if tool_name != "EEGFeatureAnalysis" or not isinstance(result, dict):
        return _compact_value(result)
    output: dict[str, Any] = {
        key: _compact_value(result[key])
        for key in (
            "feature_type",
            "channels",
            "sampling_rate",
            "sampled_for_efficiency",
            "notice",
        )
        if key in result
    }
    for domain in ("time_domain", "freq_domain", "nonlinear"):
        records = result.get(domain)
        if isinstance(records, dict):
            output[domain] = _channel_metric_summary(records)
    connectivity = result.get("connectivity")
    if isinstance(connectivity, dict):
        summary: dict[str, Any] = {
            "channels": _compact_value(connectivity.get("channels", []))
        }
        for name in (
            "pearson",
            "phase_locking_value",
            "magnitude_squared_coherence",
        ):
            matrix = connectivity.get(name)
            values = [
                float(item)
                for row in matrix or []
                for item in (row if isinstance(row, list) else [])
                if isinstance(item, numbers.Real)
            ]
            if values:
                summary[name] = _number_summary(values)
        output["connectivity"] = summary
    return output


class BrainAgent:
    def __init__(
        self,
        config: dict[str, Any],
        llm_client: JSONClient | None = None,
        supervisor_llm_client: JSONClient | None = None,
        subagent_llm_client: JSONClient | None = None,
        rag: TwoStageRAG | None = None,
        prime_minister: PrimeMinister | None = None,
        plan_reviewer: PlanReviewer | None = None,
    ):
        self.config = config
        if llm_client is None:
            llm = config["llm"]
            llm_client = OpenAIJSONClient(
                api_key=api_key_from_config(config),
                base_url=llm["base_url"],
                timeout=int(llm.get("timeout_seconds", 120)),
                retries=int(llm.get("json_retries", 2)),
                user_agent=str(llm.get("user_agent", "BrainAgent/1.0")),
            )
        self.llm = llm_client
        self.supervisor_llm = supervisor_llm_client or llm_client
        self.subagent_llm = subagent_llm_client or llm_client
        self.rag = rag or TwoStageRAG(config)
        governance = config.get("governance", {})
        self.prime_minister = (
            prime_minister
            if prime_minister is not None
            else PrimeMinister.from_config(config)
            if governance.get("enabled", False)
            else None
        )
        self.plan_reviewer = plan_reviewer or self.prime_minister
        self.history: list[dict[str, str]] = []

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        overrides: dict[str, Any] | None = None,
        llm_client: JSONClient | None = None,
        supervisor_llm_client: JSONClient | None = None,
        subagent_llm_client: JSONClient | None = None,
        rag: TwoStageRAG | None = None,
        prime_minister: PrimeMinister | None = None,
        plan_reviewer: PlanReviewer | None = None,
    ) -> "BrainAgent":
        return cls(
            load_config(path, overrides),
            llm_client=llm_client,
            supervisor_llm_client=supervisor_llm_client,
            subagent_llm_client=subagent_llm_client,
            rag=rag,
            prime_minister=prime_minister,
            plan_reviewer=plan_reviewer,
        )

    def _validate_input(self, path: str | Path) -> Path:
        resolved = Path(path).expanduser().resolve()
        roots = [Path(item).expanduser().resolve() for item in self.config["runtime"].get("allowed_data_roots", [])]
        if roots and not any(resolved == root or root in resolved.parents for root in roots):
            raise PermissionError(f"Input path is outside configured data roots: {resolved}")
        return resolved

    def _authorize_plan(
        self,
        agent_name: str,
        task: str,
        plan: dict[str, Any],
        state: SharedState,
        original_query: str,
    ) -> dict[str, Any]:
        if self.plan_reviewer is None:
            return plan
        review_state = state.summary()
        review_state["original_user_query"] = original_query
        review = self.plan_reviewer.review(agent_name, task, plan, review_state)
        state.record(
            "prime_minister_review",
            agent=agent_name,
            task=task,
            method=getattr(self.plan_reviewer, "method", "eeg_cabinet"),
            state_snapshot=review_state,
            review=review.to_dict(),
        )
        if review.verdict == "VETO":
            identifiers = sorted({item.constraint_id for item in review.violations})
            raise WorkflowVeto(
                "Pre-execution reviewer vetoed the workflow; violated constraints: "
                + ", ".join(identifiers)
            )
        return {
            "thought": plan.get("thought", ""),
            "plan": review.repaired_plan,
        }

    def _execute_task(
        self,
        agent_name: str,
        task: str,
        state: SharedState,
        sub_reports: list[dict[str, Any]],
        original_query: str,
    ) -> dict[str, Any]:
        tools = registry.schemas_for(agent_name)
        plan = self.subagent_llm.generate(
            subagent_plan_messages(agent_name, task, tools, sub_reports, state.summary()),
            self.config["llm"]["subagent_model"],
            validate_plan,
        )
        state.record(
            "subagent_plan",
            agent=agent_name,
            task=task,
            plan=plan,
            state_snapshot=state.summary(),
        )
        try:
            plan = self._authorize_plan(agent_name, task, plan, state, original_query)
        except WorkflowVeto as exc:
            report = {
                "status": "error",
                "agent": agent_name,
                "task": task,
                "result": str(exc),
            }
            state.record("subagent_veto", **report)
            return report
        execution_results: list[dict[str, Any]] = []
        replan_count = 0
        while True:
            try:
                for call in plan["plan"]:
                    result = registry.execute(agent_name, call["tool_name"], call["tool_args"], state)
                    execution_results.append(
                        {
                            "tool_name": call["tool_name"],
                            "result": _tool_result_for_llm(call["tool_name"], result),
                            "full_result_location": "trace.jsonl",
                        }
                    )
                break
            except ToolError as exc:
                if replan_count >= int(self.config["runtime"].get("max_replans", 1)):
                    report = {
                        "status": "error",
                        "agent": agent_name,
                        "task": task,
                        "result": str(exc),
                    }
                    state.record("subagent_error", **report)
                    return report
                replan_count += 1
                state.record("subagent_replan", agent=agent_name, error=str(exc), attempt=replan_count)
                plan = self.subagent_llm.generate(
                    subagent_plan_messages(
                        agent_name,
                        task,
                        tools,
                        sub_reports,
                        state.summary(),
                        error_feedback=str(exc),
                    ),
                    self.config["llm"]["subagent_model"],
                    validate_plan,
                )
                state.record(
                    "subagent_plan",
                    agent=agent_name,
                    task=task,
                    plan=plan,
                    state_snapshot=state.summary(),
                    runtime_replan=True,
                )
                try:
                    plan = self._authorize_plan(
                        agent_name,
                        task,
                        plan,
                        state,
                        original_query,
                    )
                except WorkflowVeto as veto:
                    report = {
                        "status": "error",
                        "agent": agent_name,
                        "task": task,
                        "result": str(veto),
                    }
                    state.record("subagent_veto", **report)
                    return report

        rag_query = json.dumps(
            {"task": task, "execution_results": execution_results}, ensure_ascii=False
        )
        try:
            knowledge = self.rag.retrieve(rag_query, agent_name)
        except (FileNotFoundError, RuntimeError) as exc:
            knowledge = []
            state.record("rag_unavailable", agent=agent_name, error=str(exc))
        state.record("rag_retrieval", agent=agent_name, result_count=len(knowledge))
        report = self.subagent_llm.generate(
            subagent_report_messages(
                agent_name,
                task,
                sub_reports,
                execution_results,
                knowledge,
                state.summary(),
            ),
            self.config["llm"]["subagent_model"],
            _validate_report,
        )
        state.record("subagent_report", report=report)
        return report

    def run(
        self,
        query: str,
        eeg_path: str | Path,
        annotation_path: str | Path | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if hasattr(self.llm, "reset_events"):
            self.llm.reset_events()
        eeg = self._validate_input(eeg_path)
        annotation = self._validate_input(annotation_path) if annotation_path else None
        if not eeg.exists():
            raise FileNotFoundError(eeg)
        if annotation and not annotation.exists():
            raise FileNotFoundError(annotation)
        state = SharedState.create(eeg, annotation, self.config)
        state.record("run_start", query=query, eeg_path=eeg, annotation_path=annotation)

        dispatch = self.supervisor_llm.generate(
            supervisor_dispatch_messages(query, self.history, state.summary()),
            self.config["llm"]["supervisor_model"],
            validate_dispatch,
        )
        state.record("supervisor_dispatch", dispatch=dispatch)
        sub_reports: list[dict[str, Any]] = []
        if dispatch["needs_dispatch"]:
            for item in dispatch["task_queue"]:
                try:
                    report = self._execute_task(
                        item["target_agent"],
                        item["task_content"],
                        state,
                        sub_reports,
                        query,
                    )
                except Exception as exc:
                    report = {
                        "status": "error",
                        "agent": item["target_agent"],
                        "task": item["task_content"],
                        "result": f"{type(exc).__name__}: {exc}",
                    }
                    state.record("subagent_error", **report)
                sub_reports.append(report)
            try:
                synthesis = self.supervisor_llm.generate(
                    supervisor_synthesis_messages(query, sub_reports, state.summary()),
                    self.config["llm"]["supervisor_model"],
                    _validate_synthesis,
                )
                response = synthesis["response"]
            except Exception as exc:
                state.record(
                    "run_error",
                    stage="supervisor_synthesis",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                response = "The analysis could not be synthesized because the supervisor model failed."
        else:
            response = dispatch["direct_response"]

        successful_tools = [item for item in state.trace if item["event"] == "tool_end"]
        governance_reviews = [
            item for item in state.trace if item["event"] == "prime_minister_review"
        ]
        llm_generation = (
            self.llm.generation_summary()
            if hasattr(self.llm, "generation_summary")
            else {"calls": None, "input_tokens": None, "output_tokens": None, "latency_seconds": None}
        )
        state.record("llm_generation_summary", summary=llm_generation)
        metrics = {
            "duration_seconds": time.perf_counter() - started,
            "dispatched_agents": len(dispatch["task_queue"]),
            "successful_tool_calls": len(successful_tools),
            "failed_tool_calls": sum(item["event"] == "tool_error" for item in state.trace),
            "governance_reviews": len(governance_reviews),
            "amended_workflows": sum(
                item.get("review", {}).get("verdict") == "AMEND"
                for item in governance_reviews
            ),
            "vetoed_workflows": sum(
                item.get("review", {}).get("verdict") == "VETO"
                for item in governance_reviews
            ),
            "llm_calls": llm_generation.get("calls"),
            "input_tokens": llm_generation.get("input_tokens"),
            "output_tokens": llm_generation.get("output_tokens"),
            "llm_latency_seconds": llm_generation.get("latency_seconds"),
        }
        result = {
            "response": response,
            "dispatch": dispatch,
            "sub_reports": sub_reports,
            "trace": state.trace,
            "artifacts": state.artifacts,
            "metrics": metrics,
            "run_id": state.run_id,
            "run_dir": str(state.run_dir),
            "llm_generation": llm_generation,
        }
        state.record("run_end", metrics=metrics, response=response)
        state.save_snapshot()
        (state.run_dir / "result.json").write_text(
            json.dumps(sanitize(result), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": response}])
        return result
