from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    return (last_hidden * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)


class TwoStageRAG:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.rag = config["rag"]
        self.knowledge_dir = Path(self.rag["knowledge_dir"])
        self.index_dir = Path(self.rag["index_dir"])
        self.bi_path = Path(config["assets"]["bi_encoder"])
        self.cross_path = Path(config["assets"]["cross_encoder"])
        self.device = torch.device("cpu")
        self._bi_tokenizer = None
        self._bi_model = None
        self._cross_tokenizer = None
        self._cross_model = None
        self._indexes: dict[str, Any] = {}
        self._records: dict[str, list[dict[str, Any]]] = {}
        self._load_lock = threading.RLock()

    @property
    def enabled(self) -> bool:
        return bool(self.rag.get("enabled", True))

    def _load_bi(self) -> None:
        if self._bi_model is not None:
            return
        with self._load_lock:
            if self._bi_model is not None:
                return
            if not self.bi_path.exists():
                raise FileNotFoundError(f"Bi-encoder missing: {self.bi_path}. Run bootstrap_assets.py")
            self._bi_tokenizer = AutoTokenizer.from_pretrained(self.bi_path, local_files_only=True)
            self._bi_model = AutoModel.from_pretrained(self.bi_path, local_files_only=True).to(self.device).eval()

    def _load_cross(self) -> None:
        if self._cross_model is not None:
            return
        with self._load_lock:
            if self._cross_model is not None:
                return
            if not self.cross_path.exists():
                raise FileNotFoundError(f"Cross-encoder missing: {self.cross_path}. Run bootstrap_assets.py")
            self._cross_tokenizer = AutoTokenizer.from_pretrained(self.cross_path, local_files_only=True)
            self._cross_model = (
                AutoModelForSequenceClassification.from_pretrained(self.cross_path, local_files_only=True)
                .to(self.device)
                .eval()
            )

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self._load_bi()
        vectors = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                tokens = self._bi_tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                output = self._bi_model(**tokens)
                pooled = _mean_pool(output.last_hidden_state, tokens["attention_mask"])
                vectors.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.vstack(vectors).astype("float32")

    def _read_document(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            try:
                import fitz
            except ImportError as exc:
                raise RuntimeError("PyMuPDF is required to index PDF knowledge files") from exc
            document = fitz.open(path)
            return "\n".join(page.get_text("text") for page in document)
        return path.read_text(encoding="utf-8", errors="ignore")

    def _chunks(self, text: str) -> list[str]:
        self._load_bi()
        ids = self._bi_tokenizer.encode(text, add_special_tokens=False, verbose=False)
        size = int(self.rag["chunk_tokens"])
        overlap = int(self.rag["chunk_overlap"])
        if overlap >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        chunks = []
        for start in range(0, len(ids), size - overlap):
            piece = ids[start : start + size]
            if not piece:
                break
            chunks.append(self._bi_tokenizer.decode(piece, skip_special_tokens=True))
            if start + size >= len(ids):
                break
        return chunks

    def build_indexes(self) -> dict[str, int]:
        if not self.enabled:
            return {}
        self.index_dir.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}
        for namespace in ("shared", "sleep", "emotion"):
            records = []
            folder = self.knowledge_dir / namespace
            for path in sorted(folder.rglob("*")) if folder.exists() else []:
                if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
                    continue
                for index, text in enumerate(self._chunks(self._read_document(path))):
                    records.append({"namespace": namespace, "source": str(path), "chunk": index, "text": text})
            if not records:
                continue
            vectors = self.encode([item["text"] for item in records])
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            faiss.write_index(index, str(self.index_dir / f"{namespace}.faiss"))
            (self.index_dir / f"{namespace}.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            counts[namespace] = len(records)
        self._indexes.clear()
        self._records.clear()
        return counts

    def _load_namespace(self, namespace: str) -> bool:
        if namespace in self._indexes:
            return True
        with self._load_lock:
            if namespace in self._indexes:
                return True
            index_path = self.index_dir / f"{namespace}.faiss"
            records_path = self.index_dir / f"{namespace}.json"
            if not index_path.exists() or not records_path.exists():
                return False
            self._indexes[namespace] = faiss.read_index(str(index_path))
            self._records[namespace] = json.loads(records_path.read_text(encoding="utf-8"))
            return True

    def retrieve(self, query: str, agent: str) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        domain = "sleep" if agent == "SleepAgent" else "emotion"
        candidates: list[dict[str, Any]] = []
        query_vector = self.encode([query])
        for namespace in ("shared", domain):
            if not self._load_namespace(namespace):
                continue
            top_n = min(int(self.rag["coarse_top_n"]), len(self._records[namespace]))
            scores, indices = self._indexes[namespace].search(query_vector, top_n)
            for score, index in zip(scores[0], indices[0]):
                if index < 0:
                    continue
                item = dict(self._records[namespace][index])
                item["coarse_score"] = float(score)
                candidates.append(item)
        if not candidates:
            return []

        self._load_cross()
        pairs = [(query, item["text"]) for item in candidates]
        tokens = self._cross_tokenizer(
            pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        tokens = {key: value.to(self.device) for key, value in tokens.items()}
        with torch.no_grad():
            logits = self._cross_model(**tokens).logits.squeeze(-1)
            probabilities = torch.sigmoid(logits).cpu().numpy()
        for item, probability in zip(candidates, probabilities):
            item["rerank_score"] = float(probability)
        threshold = float(self.rag["rerank_threshold"])
        filtered = [item for item in candidates if item["rerank_score"] >= threshold]
        filtered.sort(key=lambda item: item["rerank_score"], reverse=True)
        return filtered[: int(self.rag["final_top_k"])]
