from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCK = PROJECT_ROOT / "assets" / "qwen3_8b.lock.json"
ALLOW_PATTERNS = [
    "*.json",
    "*.model",
    "*.py",
    "*.safetensors",
    "LICENSE*",
    "README*",
    "merges.txt",
    "tokenizer*",
    "vocab*",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(snapshot: Path, lock: dict) -> None:
    if snapshot.name != lock["revision"]:
        raise ValueError(
            f"Snapshot revision {snapshot.name} does not match lock {lock['revision']}"
        )
    for item in lock["files"]:
        path = snapshot / item["path"]
        if not path.exists():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(item["size"]):
            raise ValueError(f"Size mismatch: {path}")
        actual = sha256(path)
        if actual != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download, pin, and verify Qwen3-8B")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", args.hf_endpoint)
    from huggingface_hub import snapshot_download

    if args.verify_only:
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        snapshot = Path(
            snapshot_download(
                repo_id=lock["model"],
                revision=lock["revision"],
                cache_dir=args.cache_dir,
                local_files_only=True,
            )
        ).resolve()
        verify(snapshot, lock)
        print(json.dumps({"verified": True, "revision": lock["revision"]}, indent=2))
        return 0

    snapshot = Path(
        snapshot_download(
            repo_id=args.model,
            revision=args.revision,
            cache_dir=args.cache_dir,
            allow_patterns=ALLOW_PATTERNS,
        )
    ).resolve()
    files = []
    for path in sorted(item for item in snapshot.rglob("*") if item.is_file()):
        files.append(
            {
                "path": str(path.relative_to(snapshot)),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    lock = {
        "model": args.model,
        "revision": snapshot.name,
        "files": files,
        "total_bytes": sum(item["size"] for item in files),
        "inference": {
            "dtype": "float16",
            "temperature": 0.2,
            "top_p": 1.0,
            "max_new_tokens": 768,
            "enable_thinking": False,
        },
    }
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    args.lock.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    verify(snapshot, lock)
    print(
        json.dumps(
            {
                "model": args.model,
                "revision": snapshot.name,
                "files": len(files),
                "total_bytes": lock["total_bytes"],
                "lock": str(args.lock.resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
