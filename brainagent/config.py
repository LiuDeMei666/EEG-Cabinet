from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def _load_project_env(path: Path) -> None:
    """Load a project-local .env without overriding an existing process environment."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if overrides:
        config = _deep_merge(config, overrides)

    # default.yaml lives in <project>/config. Keep every relative path project-local.
    project_root = config_path.parent.parent
    _load_project_env(project_root / ".env")
    config["_project_root"] = str(project_root)
    for section, keys in {
        "runtime": ["runs_dir"],
        "assets": ["sleep_checkpoint", "bi_encoder", "cross_encoder"],
        "rag": ["knowledge_dir", "index_dir"],
        "governance": ["constitution_path", "tool_registry_path"],
    }.items():
        for key in keys:
            raw = config.get(section, {}).get(key)
            if raw and not Path(raw).is_absolute():
                config[section][key] = str((project_root / raw).resolve())

    llm = config.setdefault("llm", {})
    base_env = llm.get("base_url_env", "DASHSCOPE_BASE_URL")
    llm["base_url"] = (
        os.environ.get("BRAINAGENT_BASE_URL")
        or os.environ.get(base_env)
        or llm.get("base_url", "")
    ).strip()
    llm["supervisor_model"] = os.environ.get(
        "BRAINAGENT_SUPERVISOR_MODEL", llm.get("supervisor_model", "qwen3-max")
    )
    llm["subagent_model"] = os.environ.get(
        "BRAINAGENT_SUBAGENT_MODEL", llm.get("subagent_model", "qwen-flash")
    )
    return config


def api_key_from_config(config: dict[str, Any]) -> str:
    key_name = config.get("llm", {}).get("api_key_env", "DASHSCOPE_API_KEY")
    return (os.environ.get("BRAINAGENT_API_KEY") or os.environ.get(key_name, "")).strip()
