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


class ExperimentJSONClient(JSONClient, Protocol):
    model_name: str
    temperature: float
    top_p: float
    max_new_tokens: int
    enable_thinking: bool
    backend: str

    def set_run_seed(self, seed: int) -> None: ...

    def reset_events(self) -> None: ...

    @property
    def model_revision(self) -> str: ...

    def generation_summary(self) -> dict[str, Any]: ...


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
        self.backend = "transformers"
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
            torch.manual_seed(call_seed)
            if self.device.startswith("cuda"):
                torch.cuda.manual_seed_all(call_seed)
            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": self.temperature > 0,
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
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


class VLLMOpenAIJSONClient:
    """OpenAI-compatible vLLM backend for the reliability experiment.

    This client mirrors the bookkeeping surface of TransformersJSONClient so
    existing experiment records remain comparable.
    """

    def __init__(
        self,
        model_name: str,
        *,
        served_model: str | None = None,
        base_url: str = "http://127.0.0.1:8001/v1",
        api_key: str = "EMPTY",
        timeout: int = 120,
        max_new_tokens: int = 768,
        retries: int = 2,
        temperature: float = 0.2,
        top_p: float = 1.0,
        seed: int = 20260728,
        enable_thinking: bool = False,
        revision: str | None = None,
        response_format: bool = True,
        user_agent: str = "EEG-Cabinet/vLLM",
    ) -> None:
        if OpenAI is None:
            raise RuntimeError("The openai package is required for vLLM-backed execution")
        self.model_name = served_model or model_name
        self.requested_model = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout)
        self.max_new_tokens = int(max_new_tokens)
        self.retries = int(retries)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.base_seed = int(seed)
        self.enable_thinking = bool(enable_thinking)
        self.requested_revision = revision
        self.response_format = bool(response_format)
        self.backend = "vllm"
        self.events: list[dict[str, Any]] = []
        self.client = OpenAI(
            api_key=api_key or "EMPTY",
            base_url=self.base_url,
            default_headers={"User-Agent": user_agent},
        )

    def set_run_seed(self, seed: int) -> None:
        self.base_seed = int(seed)

    def reset_events(self) -> None:
        self.events.clear()

    @property
    def model_revision(self) -> str:
        if self.requested_revision:
            return f"vllm:{self.requested_revision}"
        return f"vllm:{self.model_name}@{self.base_url}"

    def generation_summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.events),
            "input_tokens": sum(int(item.get("input_tokens", 0) or 0) for item in self.events),
            "output_tokens": sum(int(item.get("output_tokens", 0) or 0) for item in self.events),
            "latency_seconds": sum(float(item.get("latency_seconds", 0.0) or 0.0) for item in self.events),
            "events": list(self.events),
        }

    def _seed_for(self, messages: list[dict[str, str]], attempt: int) -> int:
        payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            f"{self.base_seed}|{attempt}|{payload}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") % (2**31 - 1)

    @staticmethod
    def _usage_value(usage: Any, name: str) -> int:
        if usage is None:
            return 0
        if isinstance(usage, dict):
            return int(usage.get(name, 0) or 0)
        return int(getattr(usage, name, 0) or 0)

    @staticmethod
    def _is_transient(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        transient = status in {408, 409, 429} or (
            isinstance(status, int) and status >= 500
        )
        return transient or type(exc).__name__ in {
            "APIConnectionError",
            "APITimeoutError",
            "InternalServerError",
            "RateLimitError",
        }

    @staticmethod
    def _looks_like_response_format_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return "response_format" in message and (
            "unsupported" in message
            or "not support" in message
            or "extra inputs" in message
            or "unknown" in message
            or getattr(exc, "status_code", None) in {400, 422}
        )

    def _request(self, working: list[dict[str, str]], call_seed: int, use_response_format: bool):
        extra_body: dict[str, Any] = {
            "seed": call_seed,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": working,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "timeout": self.timeout,
            "extra_body": extra_body,
        }
        if use_response_format:
            kwargs["response_format"] = {"type": "json_object"}
        return self.client.chat.completions.create(**kwargs)

    def generate(self, messages: list[dict[str, str]], model: str, validator: Validator) -> dict[str, Any]:
        working = [dict(item) for item in messages]
        last_error: Exception | None = None
        call_started = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        input_tokens = 0
        output_tokens = 0
        use_response_format = self.response_format
        for attempt in range(self.retries + 1):
            call_seed = self._seed_for(messages, attempt)
            attempt_started = time.perf_counter()
            try:
                completion = self._request(working, call_seed, use_response_format)
            except Exception as exc:
                if use_response_format and self._looks_like_response_format_error(exc):
                    use_response_format = False
                    try:
                        completion = self._request(working, call_seed, use_response_format)
                    except Exception as retry_exc:
                        last_error = retry_exc
                        if not self._is_transient(retry_exc) or attempt >= self.retries:
                            raise
                        time.sleep(min(8.0, 0.75 * (2**attempt)))
                        continue
                else:
                    last_error = exc
                    if not self._is_transient(exc) or attempt >= self.retries:
                        raise
                    time.sleep(min(8.0, 0.75 * (2**attempt)))
                    continue
            content = completion.choices[0].message.content or ""
            usage = getattr(completion, "usage", None)
            input_tokens = self._usage_value(usage, "prompt_tokens")
            generated_tokens = self._usage_value(usage, "completion_tokens")
            output_tokens += generated_tokens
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
                        "response_format": use_response_format,
                    }
                )
                self.events.append(
                    {
                        "backend": self.backend,
                        "model": self.model_name,
                        "requested_model": self.requested_model,
                        "model_revision": self.model_revision,
                        "source_revision": self.requested_revision,
                        "base_url": self.base_url,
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
                        "response_format": use_response_format,
                    }
                )
                working.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed validation: {exc}. "
                                "Return the requested corrected JSON object only; do not echo the input."
                            ),
                        },
                    ]
                )
        self.events.append(
            {
                "backend": self.backend,
                "model": self.model_name,
                "requested_model": self.requested_model,
                "model_revision": self.model_revision,
                "source_revision": self.requested_revision,
                "base_url": self.base_url,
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
        raise RuntimeError(f"vLLM model failed JSON validation after retries: {last_error}")


class NVIDIAOpenAIJSONClient(VLLMOpenAIJSONClient):
    """NVIDIA Build OpenAI-compatible client with experiment bookkeeping.

    NVIDIA Build accepts the standard chat-completions surface but does not
    accept vLLM-specific ``extra_body`` parameters. The class deliberately
    inherits validation, retry, seed bookkeeping, and event recording from the
    local vLLM client while sending only portable OpenAI-compatible fields.
    """

    def __init__(
        self,
        model_name: str,
        *,
        served_model: str | None = None,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        api_key: str | None = None,
        timeout: int = 120,
        max_new_tokens: int = 768,
        retries: int = 2,
        temperature: float = 0.2,
        top_p: float = 1.0,
        seed: int = 20260728,
        revision: str | None = None,
        response_format: bool = True,
    ) -> None:
        resolved_key = api_key or os.environ.get("NVIDIA_API_KEY", "")
        if not resolved_key:
            raise RuntimeError(
                "NVIDIA_API_KEY or --nvidia-api-key is required for NVIDIA Build execution"
            )
        super().__init__(
            model_name,
            served_model=served_model,
            base_url=base_url,
            api_key=resolved_key,
            timeout=timeout,
            max_new_tokens=max_new_tokens,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            enable_thinking=False,
            revision=revision,
            response_format=response_format,
            user_agent="EEG-Cabinet/NVIDIA-Build",
        )
        self.backend = "nvidia"

    @property
    def model_revision(self) -> str:
        if self.requested_revision:
            return f"nvidia:{self.requested_revision}"
        return f"nvidia:{self.model_name}@{self.base_url}"

    def _request(self, working: list[dict[str, str]], call_seed: int, use_response_format: bool):
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": working,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "timeout": self.timeout,
        }
        if use_response_format:
            kwargs["response_format"] = {"type": "json_object"}
        return self.client.chat.completions.create(**kwargs)


class SiliconFlowOpenAIJSONClient(VLLMOpenAIJSONClient):
    """SiliconFlow's OpenAI-compatible API client for experiment roles.

    Qwen3 enables thinking by default on SiliconFlow. Agent plans and reviews
    require compact structured output instead, so this backend sends the
    provider-specific ``enable_thinking`` flag on every request.
    """

    def __init__(
        self,
        model_name: str,
        *,
        served_model: str | None = None,
        base_url: str = "https://api.siliconflow.cn/v1",
        api_key: str | None = None,
        timeout: int = 120,
        max_new_tokens: int = 768,
        retries: int = 2,
        temperature: float = 0.2,
        top_p: float = 1.0,
        seed: int = 20260728,
        enable_thinking: bool = False,
        revision: str | None = None,
        response_format: bool = True,
    ) -> None:
        resolved_key = api_key or os.environ.get("SILICONFLOW_API_KEY", "")
        if not resolved_key:
            raise RuntimeError(
                "SILICONFLOW_API_KEY or --siliconflow-api-key is required for SiliconFlow execution"
            )
        super().__init__(
            model_name,
            served_model=served_model,
            base_url=base_url,
            api_key=resolved_key,
            timeout=timeout,
            max_new_tokens=max_new_tokens,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            enable_thinking=enable_thinking,
            revision=revision,
            response_format=response_format,
            user_agent="EEG-Cabinet/SiliconFlow",
        )
        self.backend = "siliconflow"

    @property
    def model_revision(self) -> str:
        if self.requested_revision:
            return f"siliconflow:{self.requested_revision}"
        return f"siliconflow:{self.model_name}@{self.base_url}"

    def _request(self, working: list[dict[str, str]], call_seed: int, use_response_format: bool):
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": working,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "timeout": self.timeout,
            "extra_body": {"enable_thinking": self.enable_thinking},
        }
        if use_response_format:
            kwargs["response_format"] = {"type": "json_object"}
        return self.client.chat.completions.create(**kwargs)

def create_experiment_json_client(
    *,
    backend: str,
    model: str,
    revision: str | None = None,
    device: str = "cuda:0",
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
    max_new_tokens: int = 768,
    retries: int = 1,
    temperature: float = 0.2,
    top_p: float = 1.0,
    seed: int = 20260728,
    enable_thinking: bool = False,
) -> ExperimentJSONClient:
    if backend == "transformers":
        return TransformersJSONClient(
            model,
            device=device,
            max_new_tokens=max_new_tokens,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            enable_thinking=enable_thinking,
            revision=revision,
        )
    if backend == "vllm":
        return VLLMOpenAIJSONClient(
            model,
            served_model=vllm_model,
            base_url=vllm_base_url,
            api_key=vllm_api_key,
            timeout=vllm_timeout,
            max_new_tokens=max_new_tokens,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            enable_thinking=enable_thinking,
            revision=revision,
            response_format=vllm_response_format,
        )
    if backend == "nvidia":
        return NVIDIAOpenAIJSONClient(
            model,
            served_model=nvidia_model,
            base_url=nvidia_base_url,
            api_key=nvidia_api_key,
            timeout=nvidia_timeout,
            max_new_tokens=max_new_tokens,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            revision=revision,
            response_format=vllm_response_format,
        )
    if backend == "siliconflow":
        return SiliconFlowOpenAIJSONClient(
            model,
            served_model=siliconflow_model,
            base_url=siliconflow_base_url,
            api_key=siliconflow_api_key,
            timeout=siliconflow_timeout,
            max_new_tokens=max_new_tokens,
            retries=retries,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            enable_thinking=enable_thinking,
            revision=revision,
            response_format=vllm_response_format,
        )
    raise ValueError(f"Unknown LLM backend: {backend!r}")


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
