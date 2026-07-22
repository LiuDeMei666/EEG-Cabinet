from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import sanitize


@dataclass
class SharedState:
    run_id: str
    run_dir: Path
    eeg_path: Path
    annotation_path: Path | None
    config: dict[str, Any]
    raw_original: Any = None
    raw_working: Any = None
    annotations: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    sleep_stages: list[dict[str, Any]] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._trace_path = self.run_dir / "trace.jsonl"

    @classmethod
    def create(
        cls,
        eeg_path: str | Path,
        annotation_path: str | Path | None,
        config: dict[str, Any],
    ) -> "SharedState":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        run_id = f"{stamp}-{time.time_ns() % 1_000_000_000:09d}"
        runs_dir = Path(config["runtime"]["runs_dir"])
        return cls(
            run_id=run_id,
            run_dir=runs_dir / run_id,
            eeg_path=Path(eeg_path).expanduser().resolve(),
            annotation_path=Path(annotation_path).expanduser().resolve() if annotation_path else None,
            config=config,
        )

    def resolve_input_path(self, requested: str | None, kind: str = "eeg") -> Path:
        allowed = self.eeg_path if kind == "eeg" else self.annotation_path
        if allowed is None:
            raise ValueError(f"No allowed {kind} path was supplied")
        if not requested or requested in {allowed.name, "file_name"}:
            return allowed
        candidate = Path(requested).expanduser()
        if not candidate.is_absolute():
            if candidate.name == allowed.name:
                return allowed
            candidate = (allowed.parent / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if candidate != allowed:
            raise PermissionError(f"Tool requested an unapproved {kind} path: {candidate}")
        return candidate

    def add_artifact(self, path: str | Path) -> str:
        resolved = str(Path(path).resolve())
        if resolved not in self.artifacts:
            self.artifacts.append(resolved)
        return resolved

    def record(self, event: str, **payload: Any) -> dict[str, Any]:
        item = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **sanitize(payload),
        }
        self.trace.append(item)
        with self._trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        return item

    def summary(self) -> dict[str, Any]:
        raw = self.raw_working
        return sanitize(
            {
                "eeg_file": self.eeg_path.name,
                "annotation_file": self.annotation_path.name if self.annotation_path else None,
                "loaded": raw is not None,
                "channels": list(raw.ch_names) if raw is not None else [],
                "sampling_rate": float(raw.info["sfreq"]) if raw is not None else None,
                "duration_seconds": float(raw.times[-1]) if raw is not None and raw.n_times else None,
                "metadata": self.metadata,
                "available_results": sorted(self.results),
                "sleep_stage_count": len(self.sleep_stages),
                "artifacts": self.artifacts,
            }
        )

    def save_snapshot(self) -> Path:
        path = self.run_dir / "state.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.summary(), handle, ensure_ascii=False, indent=2)
        return path

