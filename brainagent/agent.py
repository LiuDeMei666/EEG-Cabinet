from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from .config import api_key_from_config, load_config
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

# Importing registers all 11 tools.
from . import tools as _registered_tools  # noqa: F401,E402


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


class BrainAgent:
    def __init__(
        self,
        config: dict[str, Any],
        llm_client: JSONClient | None = None,
        rag: TwoStageRAG | None = None,
    ):
        self.config = config
        if llm_client is None:
            llm = config["llm"]
            llm_client = OpenAIJSONClient(
                api_key=api_key_from_config(config),
                base_url=llm["base_url"],
                timeout=int(llm.get("timeout_seconds", 120)),
                retries=int(llm.get("json_retries", 2)),
            )
        self.llm = llm_client
        self.rag = rag or TwoStageRAG(config)
        self.history: list[dict[str, str]] = []

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        overrides: dict[str, Any] | None = None,
        llm_client: JSONClient | None = None,
        rag: TwoStageRAG | None = None,
    ) -> "BrainAgent":
        return cls(load_config(path, overrides), llm_client=llm_client, rag=rag)

    def _validate_input(self, path: str | Path) -> Path:
        resolved = Path(path).expanduser().resolve()
        roots = [Path(item).expanduser().resolve() for item in self.config["runtime"].get("allowed_data_roots", [])]
        if roots and not any(resolved == root or root in resolved.parents for root in roots):
            raise PermissionError(f"Input path is outside configured data roots: {resolved}")
        return resolved

    def _execute_task(
        self,
        agent_name: str,
        task: str,
        state: SharedState,
        sub_reports: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tools = registry.schemas_for(agent_name)
        plan = self.llm.generate(
            subagent_plan_messages(agent_name, task, tools, sub_reports, state.summary()),
            self.config["llm"]["subagent_model"],
            validate_plan,
        )
        state.record("subagent_plan", agent=agent_name, task=task, plan=plan)
        execution_results: list[dict[str, Any]] = []
        replan_count = 0
        while True:
            try:
                for call in plan["plan"]:
                    result = registry.execute(agent_name, call["tool_name"], call["tool_args"], state)
                    execution_results.append({"tool_name": call["tool_name"], "result": sanitize(result)})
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
                plan = self.llm.generate(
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

        rag_query = json.dumps(
            {"task": task, "execution_results": execution_results}, ensure_ascii=False
        )
        try:
            knowledge = self.rag.retrieve(rag_query, agent_name)
        except (FileNotFoundError, RuntimeError) as exc:
            knowledge = []
            state.record("rag_unavailable", agent=agent_name, error=str(exc))
        state.record("rag_retrieval", agent=agent_name, result_count=len(knowledge))
        report = self.llm.generate(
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
        eeg = self._validate_input(eeg_path)
        annotation = self._validate_input(annotation_path) if annotation_path else None
        if not eeg.exists():
            raise FileNotFoundError(eeg)
        if annotation and not annotation.exists():
            raise FileNotFoundError(annotation)
        state = SharedState.create(eeg, annotation, self.config)
        state.record("run_start", query=query, eeg_path=eeg, annotation_path=annotation)

        dispatch = self.llm.generate(
            supervisor_dispatch_messages(query, self.history, state.summary()),
            self.config["llm"]["supervisor_model"],
            validate_dispatch,
        )
        state.record("supervisor_dispatch", dispatch=dispatch)
        sub_reports: list[dict[str, Any]] = []
        if dispatch["needs_dispatch"]:
            for item in dispatch["task_queue"]:
                sub_reports.append(
                    self._execute_task(item["target_agent"], item["task_content"], state, sub_reports)
                )
            synthesis = self.llm.generate(
                supervisor_synthesis_messages(query, sub_reports, state.summary()),
                self.config["llm"]["supervisor_model"],
                _validate_synthesis,
            )
            response = synthesis["response"]
        else:
            response = dispatch["direct_response"]

        successful_tools = [item for item in state.trace if item["event"] == "tool_end"]
        metrics = {
            "duration_seconds": time.perf_counter() - started,
            "dispatched_agents": len(dispatch["task_queue"]),
            "successful_tool_calls": len(successful_tools),
            "failed_tool_calls": sum(item["event"] == "tool_error" for item in state.trace),
        }
        result = {
            "response": response,
            "dispatch": dispatch,
            "sub_reports": sub_reports,
            "trace": state.trace,
            "artifacts": state.artifacts,
            "metrics": metrics,
            "run_id": state.run_id,
        }
        state.record("run_end", metrics=metrics, response=response)
        state.save_snapshot()
        (state.run_dir / "result.json").write_text(
            json.dumps(sanitize(result), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": response}])
        return result
