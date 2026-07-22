from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EEGAGENT = Path("/home/quanyj/LIUDEMEI/projects/EEG/EEGAgent")
MODEL_FILES = {
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prune_model_directory(path: Path) -> None:
    """Remove unused framework/ONNX variants from a verified project-local model directory."""
    models_root = (PROJECT_ROOT / "assets" / "models").resolve()
    resolved = path.resolve()
    resolved.relative_to(models_root)
    for child in resolved.iterdir():
        if child.is_file() and child.name not in MODEL_FILES:
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare BrainAgent local model assets")
    parser.add_argument("--eegagent", type=Path, default=DEFAULT_EEGAGENT)
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--skip-existing-docs", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", args.hf_endpoint)
    from huggingface_hub import snapshot_download

    checkpoints = PROJECT_ROOT / "assets" / "checkpoints"
    models = PROJECT_ROOT / "assets" / "models"
    checkpoints.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    source_checkpoint = args.eegagent / "tools" / "localModels" / "sleepStage.pth"
    target_checkpoint = checkpoints / "sleepStage.pth"
    if not source_checkpoint.exists():
        raise FileNotFoundError(source_checkpoint)
    shutil.copy2(source_checkpoint, target_checkpoint)

    repositories = {
        "sentence-transformers/all-MiniLM-L6-v2": models / "all-MiniLM-L6-v2",
        "cross-encoder/ms-marco-MiniLM-L-6-v2": models / "ms-marco-MiniLM-L-6-v2",
    }
    for repository, target in repositories.items():
        snapshot_download(repo_id=repository, local_dir=target, allow_patterns=sorted(MODEL_FILES))
        prune_model_directory(target)

    copied_docs = []
    if not args.skip_existing_docs:
        source_docs = args.eegagent / "RAG" / "docs"
        target_docs = PROJECT_ROOT / "knowledge" / "shared" / "existing_eegagent_docs"
        target_docs.mkdir(parents=True, exist_ok=True)
        for source in source_docs.glob("*"):
            if source.is_file() and source.suffix.lower() in {".pdf", ".txt", ".md"}:
                target = target_docs / source.name
                shutil.copy2(source, target)
                copied_docs.append(str(target.relative_to(PROJECT_ROOT)))

    manifest = {
        "sleep_checkpoint": {
            "path": str(target_checkpoint.relative_to(PROJECT_ROOT)),
            "sha256": sha256(target_checkpoint),
        },
        "models": {repository: str(target.relative_to(PROJECT_ROOT)) for repository, target in repositories.items()},
        "copied_docs": copied_docs,
    }
    manifest_path = PROJECT_ROOT / "assets" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
