from __future__ import annotations

import json
import re
from typing import Any, Callable, Protocol

from openai import OpenAI

from .schemas import extract_json_object


Validator = Callable[[dict[str, Any]], dict[str, Any]]


class JSONClient(Protocol):
    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]: ...


class OpenAIJSONClient:
    def __init__(self, api_key: str, base_url: str, timeout: int = 120, retries: int = 2):
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is required for live BrainAgent execution")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.timeout = timeout
        self.retries = retries

    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]:
        working = [dict(item) for item in messages]
        last_error: Exception | None = None
        for _ in range(self.retries + 1):
            completion = self.client.chat.completions.create(
                model=model,
                messages=working,
                response_format={"type": "json_object"},
                timeout=self.timeout,
            )
            content = completion.choices[0].message.content or ""
            try:
                return validator(extract_json_object(content))
            except Exception as exc:
                last_error = exc
                working.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": f"Your previous output failed validation: {exc}. Return corrected JSON only.",
                        },
                    ]
                )
        raise RuntimeError(f"Model failed JSON validation after retries: {last_error}")


class RuleBasedMockClient:
    """Deterministic paper-example planner used by tests and offline benchmarks."""

    @staticmethod
    def _payload(messages: list[dict[str, str]]) -> dict[str, Any]:
        try:
            return json.loads(messages[-1]["content"])
        except Exception:
            return {}

    @staticmethod
    def _has(text: str, *terms: str) -> bool:
        lowered = text.lower()
        return any(term.lower() in lowered for term in terms)

    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]:
        system = messages[0]["content"]
        payload = self._payload(messages)
        if "SUPERVISOR_DISPATCH" in system:
            query = str(payload.get("user_input", ""))
            sleep = self._has(query, "sleep", "hypnogram", "n3", "slow wave", "睡眠", "慢波")
            emotion = self._has(query, "emotion", "fatigue", "workload", "stability", "情绪", "疲劳", "工作负荷")
            if sleep and emotion:
                file_match = re.search(r"(?:load\s+)?([^\s,]+\.(?:edf|bdf|fif))", query, flags=re.I)
                file_name = file_match.group(1) if file_match else "file_name"
                if self._has(query, "alpha band", "8-13", "8–13"):
                    emotion_task = (
                        f"Load {file_name}. Apply an 8-13 Hz bandpass filter, visualize the PSD, "
                        "and analyze emotional stability complexity."
                    )
                else:
                    emotion_task = f"Load {file_name}. Analyze Mental Fatigue Workload and Emotional Stability."
                if self._has(query, "n3", "slow wave", "慢波"):
                    sleep_task = (
                        "Detect deep sleep (N3 Slow Waves), calculate sleep efficiency, "
                        "and generate a sleep report focused on restorative sleep."
                    )
                else:
                    sleep_task = "Generate a sleep architecture report and assess ease of falling asleep."
                queue = [
                    {"target_agent": "EmotionAgent", "task_content": emotion_task},
                    {"target_agent": "SleepAgent", "task_content": sleep_task},
                ]
            elif sleep:
                queue = [{"target_agent": "SleepAgent", "task_content": query}]
            else:
                queue = [{"target_agent": "EmotionAgent", "task_content": query}]
            return validator(
                {
                    "thought_process": "Deterministic routing for offline validation.",
                    "needs_dispatch": True,
                    "direct_response": None,
                    "task_queue": queue,
                }
            )

        if "SUBAGENT_PLAN" in system:
            task = str(payload.get("assigned_task", ""))
            agent_match = re.search(r"SUBAGENT_PLAN:([^\]]+)", system)
            agent = agent_match.group(1) if agent_match else "EmotionAgent"
            lower = task.lower()
            file_name = payload.get("current_system_state", {}).get("eeg_file", "file_name")
            plan: list[dict[str, Any]] = []
            loaded = bool(payload.get("current_system_state", {}).get("loaded"))
            if self._has(lower, "load", "file", "edf", "加载") and not loaded:
                plan.append({"tool_name": "EEGFileLoader", "tool_args": {"file_path": file_name}})
            preprocess: dict[str, Any] = {}
            band = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*hz", lower)
            if band:
                preprocess["bandpass_range"] = [float(band.group(1)), float(band.group(2))]
            if self._has(lower, "first 30 second", "first 30s", "前30秒"):
                preprocess.update({"start_time": 0, "end_time": 30})
            if "alpha band" in lower and "8-13" not in lower and "8–13" not in lower:
                preprocess["bandpass_range"] = [8.0, 13.0]
            if preprocess:
                plan.append({"tool_name": "EEGPreprocessor", "tool_args": preprocess})
            if self._has(lower, "quality", "质量"):
                # Paper case orders quality before preprocessing.
                quality = {"tool_name": "EEGQualityAssessor", "tool_args": {}}
                insert_at = 1 if plan and plan[0]["tool_name"] == "EEGFileLoader" else 0
                plan.insert(insert_at, quality)
            if agent == "EmotionAgent":
                wants_plot = self._has(lower, "plot", "visualize", "draw", "psd", "可视化")
                wants_feature = self._has(lower, "feature", "特征")
                plot_call = {
                    "tool_name": "EEGPloter",
                    "tool_args": {"plot_type": "psd" if "psd" in lower or "spectral" in lower else "raw"},
                }
                feature_call = {
                    "tool_name": "EEGFeatureAnalysis",
                    "tool_args": {
                        "feature_type": "freq_domain" if self._has(lower, "frequency", "spectral") else "time_domain"
                    },
                }
                feature_position = lower.find("feature")
                plot_positions = [position for term in ("plot", "visualize", "draw", "psd") if (position := lower.find(term)) >= 0]
                plot_position = min(plot_positions) if plot_positions else -1
                if wants_feature and wants_plot and 0 <= feature_position < plot_position:
                    plan.extend([feature_call, plot_call])
                else:
                    if wants_plot:
                        plan.append(plot_call)
                    if wants_feature:
                        plan.append(feature_call)
                if self._has(lower, "fatigue", "workload", "疲劳", "工作负荷"):
                    plan.append({"tool_name": "MentalWorkloadCalculator", "tool_args": {}})
                if self._has(lower, "emotion", "stability", "情绪", "稳定"):
                    plan.append({"tool_name": "EmotionStabilityAnalyzer", "tool_args": {}})
            else:
                if self._has(lower, "sleep", "hypnogram", "n3", "slow wave", "efficiency", "report", "睡眠", "慢波"):
                    plan.append({"tool_name": "SleepStager", "tool_args": {}})
                if self._has(lower, "hypnogram", "睡眠图"):
                    plan.append({"tool_name": "SleepHypnogramsPloter", "tool_args": {}})
                if self._has(lower, "n3", "slow wave", "慢波"):
                    plan.append({"tool_name": "SleepSlowWaveDetector", "tool_args": {}})
                if self._has(lower, "efficiency", "report", "architecture", "restorative", "睡眠", "报告") and not self._has(lower, "hypnogram"):
                    plan.append({"tool_name": "SleepReportGenerator", "tool_args": {}})
            return validator({"thought": "Deterministic complete paper-example plan.", "plan": plan})

        if "SUBAGENT_REPORT" in system:
            agent_match = re.search(r"SUBAGENT_REPORT:([^\]]+)", system)
            agent = agent_match.group(1) if agent_match else "Agent"
            outputs = payload.get("execution_outputs", [])
            return validator(
                {
                    "status": "success",
                    "agent": agent,
                    "task": str(payload.get("assigned_task", ""))[:200],
                    "result": f"Completed {len(outputs)} planned tools successfully. Research-use analysis only.",
                }
            )

        if "SUPERVISOR_SYNTHESIS" in system:
            reports = payload.get("sub_reports", [])
            return validator(
                {
                    "response": " ".join(str(item.get("result", "")) for item in reports)
                    + " This output is for research use only and is not a medical diagnosis."
                }
            )
        raise RuntimeError("Unknown mock prompt type")
