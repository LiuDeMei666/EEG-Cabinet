from __future__ import annotations

import json
import os
import re
import time
import hashlib
from pathlib import Path
from typing import Any, Callable, Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from openai import OpenAI
except ImportError:  # Local-only experiment environments do not require the API SDK.
    OpenAI = None

from .schemas import extract_json_object


Validator = Callable[[dict[str, Any]], dict[str, Any]]


def _extract_validated_json(content: str, validator: Validator) -> dict[str, Any]:
    errors: list[Exception] = []
    candidates: list[dict[str, Any]] = []
    try:
        candidates.append(extract_json_object(content))
    except Exception as exc:
        errors.append(exc)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", content):
        try:
            candidate, _ = decoder.raw_decode(content, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        try:
            return validator(candidate)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[-1]
    raise ValueError("No JSON object found in model output")


class JSONClient(Protocol):
    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]: ...


class OpenAIJSONClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: int = 120,
        retries: int = 2,
        user_agent: str = "BrainAgent/1.0",
    ):
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is required for live BrainAgent execution")
        if OpenAI is None:
            raise RuntimeError("The openai package is required for API-backed execution")
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={"User-Agent": user_agent},
        )
        self.timeout = timeout
        self.retries = retries

    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]:
        working = [dict(item) for item in messages]
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=model,
                    messages=working,
                    response_format={"type": "json_object"},
                    timeout=self.timeout,
                )
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)
                transient = status in {408, 409, 429} or (
                    isinstance(status, int) and status >= 500
                )
                transient = transient or type(exc).__name__ in {
                    "APIConnectionError",
                    "APITimeoutError",
                    "InternalServerError",
                    "RateLimitError",
                }
                if not transient or attempt >= self.retries:
                    raise
                time.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            content = completion.choices[0].message.content or ""
            try:
                return _extract_validated_json(content, validator)
            except Exception as exc:
                last_error = ValueError(f"{exc}; output_prefix={content[:200]!r}")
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


class TransformersJSONClient:
    """One-process, one-model local JSON backend used by the reliability experiment."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda:0",
        max_new_tokens: int = 768,
        retries: int = 2,
        temperature: float = 0.2,
        top_p: float = 1.0,
        seed: int = 20260728,
        enable_thinking: bool = False,
        revision: str | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.retries = int(retries)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.base_seed = int(seed)
        self.enable_thinking = bool(enable_thinking)
        self.requested_revision = revision
        self._tokenizer = None
        self._model = None
        self._source: Path | None = None
        self._model_revision: str | None = None
        self.events: list[dict[str, Any]] = []

    def set_run_seed(self, seed: int) -> None:
        self.base_seed = int(seed)

    def reset_events(self) -> None:
        self.events.clear()

    @property
    def model_revision(self) -> str:
        self._resolve_source()
        return str(self._model_revision or self.requested_revision or "unknown")

    def generation_summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.events),
            "input_tokens": sum(int(item.get("input_tokens", 0)) for item in self.events),
            "output_tokens": sum(int(item.get("output_tokens", 0)) for item in self.events),
            "latency_seconds": sum(float(item.get("latency_seconds", 0.0)) for item in self.events),
            "events": list(self.events),
        }

    def _resolve_source(self) -> Path:
        if self._source is not None:
            return self._source
        source = Path(self.model_name).expanduser()
        if source.exists():
            source = source.resolve()
            revision = self.requested_revision or source.name
        else:
            hub = Path(
                os.environ.get(
                    "HF_HUB_CACHE",
                    Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
                    / "hub",
                )
            )
            repository = hub / ("models--" + self.model_name.replace("/", "--"))
            if self.requested_revision:
                candidate = repository / "snapshots" / self.requested_revision
                if not candidate.exists():
                    raise FileNotFoundError(
                        f"Pinned local revision {self.requested_revision!r} is missing for "
                        f"{self.model_name}"
                    )
                source = candidate
                revision = self.requested_revision
            else:
                reference = repository / "refs" / "main"
                if not reference.exists():
                    raise FileNotFoundError(
                        f"Local Hugging Face cache is incomplete for {self.model_name}"
                    )
                revision = reference.read_text(encoding="utf-8").strip()
                source = repository / "snapshots" / revision
        if not source.exists():
            raise FileNotFoundError(f"Resolved model snapshot does not exist: {source}")
        self._source = source
        self._model_revision = revision
        return source

    def _load(self):
        if self._model is not None:
            return
        source = self._resolve_source()
        tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            str(source),
            dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
        model.to(self.device)
        model.eval()
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        self._tokenizer = tokenizer
        self._model = model

    def _seed_for(self, messages: list[dict[str, str]], attempt: int) -> int:
        payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            f"{self.base_seed}|{attempt}|{payload}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") % (2**31 - 1)

    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]:
        self._load()
        working = [dict(item) for item in messages]
        last_error: Exception | None = None
        call_started = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        input_tokens = 0
        output_tokens = 0
        for attempt in range(self.retries + 1):
            template_kwargs = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if "qwen" in self.model_name.lower():
                template_kwargs["enable_thinking"] = self.enable_thinking
            try:
                prompt = self._tokenizer.apply_chat_template(working, **template_kwargs)
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                prompt = self._tokenizer.apply_chat_template(working, **template_kwargs)
            encoded = self._tokenizer(prompt, return_tensors="pt").to(self.device)
            input_tokens = int(encoded["input_ids"].shape[1])
            call_seed = self._seed_for(messages, attempt)
            generator = torch.Generator(device=self.device)
            generator.manual_seed(call_seed)
            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": self.temperature > 0,
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
                "generator": generator,
            }
            if self.temperature > 0:
                generation_kwargs["temperature"] = self.temperature
                generation_kwargs["top_p"] = self.top_p
            attempt_started = time.perf_counter()
            with torch.inference_mode():
                generated = self._model.generate(
                    **encoded,
                    **generation_kwargs,
                )
            generated_tokens = int(generated.shape[1] - encoded["input_ids"].shape[1])
            output_tokens += generated_tokens
            continuation = self._tokenizer.decode(
                generated[0, encoded["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            content = continuation.strip()
            try:
                value = _extract_validated_json(content, validator)
                attempts.append(
                    {
                        "attempt": attempt + 1,
                        "seed": call_seed,
                        "output_tokens": generated_tokens,
                        "latency_seconds": time.perf_counter() - attempt_started,
                        "raw_output": content,
                        "validation_error": None,
                    }
                )
                self.events.append(
                    {
                        "model": self.model_name,
                        "model_revision": self.model_revision,
                        "base_seed": self.base_seed,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "max_new_tokens": self.max_new_tokens,
                        "thinking": self.enable_thinking,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "latency_seconds": time.perf_counter() - call_started,
                        "attempts": attempts,
                    }
                )
                return value
            except Exception as exc:
                last_error = ValueError(f"{exc}; output_prefix={content[:200]!r}")
                attempts.append(
                    {
                        "attempt": attempt + 1,
                        "seed": call_seed,
                        "output_tokens": generated_tokens,
                        "latency_seconds": time.perf_counter() - attempt_started,
                        "raw_output": content,
                        "validation_error": str(exc),
                    }
                )
                working.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed validation: {exc}. "
                            "Return the requested corrected JSON object only; do not echo the input."
                        ),
                    }
                )
        self.events.append(
            {
                "model": self.model_name,
                "model_revision": self.model_revision,
                "base_seed": self.base_seed,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_new_tokens": self.max_new_tokens,
                "thinking": self.enable_thinking,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_seconds": time.perf_counter() - call_started,
                "attempts": attempts,
                "failed": True,
            }
        )
        raise RuntimeError(f"Local model failed JSON validation after retries: {last_error}")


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
            sleep = self._has(
                query,
                "sleep",
                "hypnogram",
                "n3",
                "slow wave",
                "spindle",
                "k-complex",
                "arousal",
                "insomnia",
                "restorative",
                "睡眠",
                "慢波",
            )
            emotion = self._has(
                query,
                "emotion",
                "fatigue",
                "workload",
                "stability",
                "anxiety",
                "stress",
                "burnout",
                "depression",
                "mood",
                "alpha asymmetry",
                "biomarker",
                "情绪",
                "疲劳",
                "工作负荷",
            )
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
                if self._has(lower, "alpha asymmetry", "faa", "hemispheric asymmetry"):
                    channels = re.findall(
                        r"\b([FCO][1-4](?:[-/][AM][12])?)\b", task, flags=re.I
                    )
                    left = channels[0] if channels else "F3"
                    right = channels[1] if len(channels) > 1 else "F4"
                    plan.append(
                        {
                            "tool_name": "EmotionFAAAnalyzer",
                            "tool_args": {"left_ch": left, "right_ch": right},
                        }
                    )
                if self._has(
                    lower,
                    "biomarker",
                    "bar",
                    "tbr",
                    "tar",
                    "alpha peak",
                    "stress",
                    "anxiety",
                    "depression",
                    "burnout",
                    "mental-health",
                    "mental health",
                ):
                    plan.append({"tool_name": "EmotionBiomarkerExtractor", "tool_args": {}})
                if self._has(lower, "mental-health risk", "mental health risk", "depression", "burnout"):
                    precursor_names = {item["tool_name"] for item in plan}
                    if "EmotionStabilityAnalyzer" not in precursor_names:
                        plan.append({"tool_name": "EmotionStabilityAnalyzer", "tool_args": {}})
                    if len(
                        {
                            item["tool_name"]
                            for item in plan
                            if item["tool_name"]
                            in {
                                "EmotionFAAAnalyzer",
                                "EmotionBiomarkerExtractor",
                                "EmotionStabilityAnalyzer",
                                "MentalWorkloadCalculator",
                            }
                        }
                    ) < 2:
                        plan.append({"tool_name": "MentalWorkloadCalculator", "tool_args": {}})
                    plan.append({"tool_name": "MentalHealthRiskAssessor", "tool_args": {}})
            else:
                if self._has(
                    lower,
                    "sleep",
                    "hypnogram",
                    "n3",
                    "slow wave",
                    "efficiency",
                    "report",
                    "spindle",
                    "arousal",
                    "risk",
                    "insomnia",
                    "restorative",
                    "睡眠",
                    "慢波",
                ):
                    plan.append({"tool_name": "SleepStager", "tool_args": {}})
                if self._has(lower, "hypnogram", "睡眠图"):
                    plan.append({"tool_name": "SleepHypnogramsPloter", "tool_args": {}})
                if self._has(lower, "spindle"):
                    plan.append({"tool_name": "SleepSpindleDetector", "tool_args": {}})
                if self._has(lower, "k-complex", "k complex"):
                    plan.append(
                        {
                            "tool_name": "SleepKComplexDetector",
                            "tool_args": {"plot_k_complex": self._has(lower, "plot", "visualize")},
                        }
                    )
                if self._has(lower, "n3", "slow wave", "慢波"):
                    plan.append({"tool_name": "SleepSlowWaveDetector", "tool_args": {}})
                if self._has(lower, "arousal", "fragment"):
                    plan.append({"tool_name": "SleepArousalDetector", "tool_args": {}})
                if self._has(lower, "spectrogram", "spectral dynamics"):
                    plan.append({"tool_name": "SleepSpectrogramPloter", "tool_args": {}})
                if self._has(lower, "disorder risk", "sleep disorder", "comprehensive research-only sleep"):
                    existing = {item["tool_name"] for item in plan}
                    for name in (
                        "SleepSpindleDetector",
                        "SleepKComplexDetector",
                        "SleepArousalDetector",
                    ):
                        if name not in existing:
                            plan.append({"tool_name": name, "tool_args": {}})
                    plan.append({"tool_name": "SleepDisorderRiskAssessor", "tool_args": {}})
                if self._has(lower, "efficiency", "report", "architecture", "restorative", "睡眠", "报告") and not self._has(lower, "hypnogram"):
                    plan.append({"tool_name": "SleepReportGenerator", "tool_args": {}})
            if self._has(lower, "save", ".npy"):
                filename_match = re.search(r"([A-Za-z0-9_.-]+\.npy)", task)
                args: dict[str, Any] = {
                    "save_path_file": filename_match.group(1) if filename_match else "processed_eeg.npy"
                }
                slice_match = re.search(r"(\d+(?:\.\d+)?)\s*[- ]?second slices", lower)
                if slice_match:
                    args["slice_duration"] = float(slice_match.group(1))
                plan.append({"tool_name": "EEGSaver", "tool_args": args})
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
