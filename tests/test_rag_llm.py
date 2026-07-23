from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from brainagent.llm import OpenAIJSONClient, _extract_validated_json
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


class DummyTokenizer:
    def __call__(self, pairs, **kwargs):
        count = len(pairs)
        return {"input_ids": torch.ones((count, 3), dtype=torch.long), "attention_mask": torch.ones((count, 3), dtype=torch.long)}


class DummyCross:
    def __call__(self, **kwargs):
        count = kwargs["input_ids"].shape[0]
        return SimpleNamespace(logits=torch.linspace(2.0, -2.0, count).reshape(-1, 1))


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
