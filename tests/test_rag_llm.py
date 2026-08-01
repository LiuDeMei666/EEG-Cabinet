from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from brainagent.llm import (
    NVIDIAOpenAIJSONClient,
    SiliconFlowOpenAIJSONClient,
    OpenAIJSONClient,
    VLLMOpenAIJSONClient,
    _extract_validated_json,
    create_experiment_json_client,
)
from brainagent.rag import TwoStageRAG


def test_openai_json_client_retries_invalid_output(monkeypatch):
    client = OpenAIJSONClient("test-key", "https://example.invalid", retries=1)
    assert client.client.default_headers["User-Agent"] == "BrainAgent/1.0"
    responses = iter(["not json", '{"ok": true}'])

    def create(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))]
        )

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    value = client.generate(
        [{"role": "user", "content": "x"}], "mock", lambda item: item if item.get("ok") else (_ for _ in ()).throw(ValueError("bad"))
    )
    assert value == {"ok": True}


def test_json_extraction_skips_unvalidated_prefix_object():
    content = '{}\n```json\n{"plan": []}\n```'
    value = _extract_validated_json(
        content,
        lambda item: item
        if isinstance(item.get("plan"), list)
        else (_ for _ in ()).throw(ValueError("plan missing")),
    )
    assert value == {"plan": []}


def test_vllm_json_client_records_generation_and_disables_thinking(monkeypatch):
    client = VLLMOpenAIJSONClient(
        "Qwen/Qwen3-8B",
        revision="pinned-revision",
        retries=0,
        seed=17,
        enable_thinking=False,
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
        )

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    value = client.generate(
        [{"role": "user", "content": "x"}],
        "ignored-by-served-model",
        lambda item: item,
    )

    assert value == {"ok": True}
    assert requests[0]["model"] == "Qwen/Qwen3-8B"
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert isinstance(requests[0]["extra_body"]["seed"], int)
    assert client.model_revision == "vllm:pinned-revision"
    assert client.generation_summary()["input_tokens"] == 11
    assert client.generation_summary()["output_tokens"] == 4
    assert client.events[0]["backend"] == "vllm"


def test_vllm_client_falls_back_when_response_format_is_unsupported(monkeypatch):
    client = VLLMOpenAIJSONClient("served-model", retries=0)
    requests = []

    class UnsupportedResponseFormat(Exception):
        status_code = 400

    def create(**kwargs):
        requests.append(kwargs)
        if "response_format" in kwargs:
            raise UnsupportedResponseFormat("response_format is unsupported")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=None,
        )

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    assert client.generate(
        [{"role": "user", "content": "x"}],
        "served-model",
        lambda item: item,
    ) == {"ok": True}
    assert len(requests) == 2
    assert "response_format" not in requests[1]


def test_experiment_client_factory_preserves_transformers_default():
    client = create_experiment_json_client(
        backend="transformers",
        model="Qwen/Qwen3-8B",
    )
    assert client.backend == "transformers"


def test_nvidia_client_uses_portable_openai_fields(monkeypatch):
    client = NVIDIAOpenAIJSONClient(
        "openai/gpt-oss-120b",
        api_key="test-key",
        revision="nvidia-pinned",
        retries=0,
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=3),
        )

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    value = client.generate(
        [{"role": "user", "content": "x"}],
        "ignored-by-served-model",
        lambda item: item,
    )

    assert value == {"ok": True}
    assert client.backend == "nvidia"
    assert client.model_revision == "nvidia:nvidia-pinned"
    assert requests[0]["model"] == "openai/gpt-oss-120b"
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert "extra_body" not in requests[0]


class DummyTokenizer:
    def __call__(self, pairs, **kwargs):
        count = len(pairs)
        return {"input_ids": torch.ones((count, 3), dtype=torch.long), "attention_mask": torch.ones((count, 3), dtype=torch.long)}


class DummyCross:
    def __call__(self, **kwargs):
        count = kwargs["input_ids"].shape[0]
        return SimpleNamespace(logits=torch.linspace(2.0, -2.0, count).reshape(-1, 1))


def test_siliconflow_client_disables_thinking_with_extra_body(monkeypatch):
    client = SiliconFlowOpenAIJSONClient(
        "Qwen/Qwen3-8B", api_key="test-key", revision="siliconflow-pinned", retries=0, enable_thinking=False
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=4),
        )

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    assert client.generate([ {"role": "user", "content": "x"} ], "ignored", lambda item: item) == {"ok": True}
    assert client.backend == "siliconflow"
    assert client.model_revision == "siliconflow:siliconflow-pinned"
    assert requests[0]["model"] == "Qwen/Qwen3-8B"
    assert requests[0]["extra_body"]["enable_thinking"] is False


def test_two_stage_rag_namespace_and_reranking(test_config, tmp_path, monkeypatch):
    test_config["rag"].update({"enabled": True, "rerank_threshold": 0.5, "final_top_k": 2})
    test_config["rag"]["index_dir"] = str(tmp_path / "indexes")
    rag = TwoStageRAG(test_config)
    rag.index_dir.mkdir(parents=True)
    records = {
        "shared": [{"namespace": "shared", "source": "s", "chunk": 0, "text": "EEG bands"}],
        "sleep": [{"namespace": "sleep", "source": "z", "chunk": 0, "text": "sleep efficiency"}],
    }
    import faiss
    import json

    for namespace, items in records.items():
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1.0, 0.0]], dtype="float32"))
        faiss.write_index(index, str(rag.index_dir / f"{namespace}.faiss"))
        (rag.index_dir / f"{namespace}.json").write_text(json.dumps(items), encoding="utf-8")
    monkeypatch.setattr(rag, "encode", lambda texts: np.array([[1.0, 0.0]], dtype="float32"))
    monkeypatch.setattr(rag, "_load_cross", lambda: None)
    rag._cross_tokenizer = DummyTokenizer()
    rag._cross_model = DummyCross()
    output = rag.retrieve("sleep", "SleepAgent")
    assert output
    assert {item["namespace"] for item in output} <= {"shared", "sleep"}
    assert all(item["rerank_score"] >= 0.5 for item in output)
