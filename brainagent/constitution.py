from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONSTITUTION_PATH = PROJECT_ROOT / "constraints" / "eeg_constitution_v0.1.json"
DEFAULT_TOOL_CONTRACTS_PATH = PROJECT_ROOT / "constraints" / "tool_registry_v0.1.json"


class ConstitutionError(ValueError):
    """Raised when a constitution or tool-contract document is malformed."""


@dataclass(frozen=True)
class ToolContract:
    name: str
    agents: frozenset[str]
    requires: tuple[str, ...]
    requires_any: tuple[str, ...]
    requires_any_count: int
    produces: tuple[str, ...]
    invalidates: tuple[str, ...]
    argument_aliases: dict[str, str]

    @classmethod
    def from_dict(cls, name: str, value: dict[str, Any]) -> "ToolContract":
        if not isinstance(value, dict):
            raise ConstitutionError(f"Contract for {name} must be an object")
        return cls(
            name=name,
            agents=frozenset(str(item) for item in value.get("agents", [])),
            requires=tuple(str(item) for item in value.get("requires", [])),
            requires_any=tuple(str(item) for item in value.get("requires_any", [])),
            requires_any_count=int(value.get("requires_any_count", 0)),
            produces=tuple(str(item) for item in value.get("produces", [name])),
            invalidates=tuple(str(item) for item in value.get("invalidates", [])),
            argument_aliases={
                str(alias): str(canonical)
                for alias, canonical in value.get("argument_aliases", {}).items()
            },
        )


@dataclass(frozen=True)
class ConstraintDefinition:
    constraint_id: str
    name: str
    category: str
    severity: str
    checker: str
    description: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ConstraintDefinition":
        required = ("constraint_id", "name", "category", "severity", "checker")
        missing = [field for field in required if not str(value.get(field, "")).strip()]
        if missing:
            raise ConstitutionError(f"Constraint is missing fields: {missing}")
        severity = str(value["severity"]).lower()
        if severity not in {"hard", "conditional", "soft"}:
            raise ConstitutionError(f"Unsupported constraint severity: {severity}")
        return cls(
            constraint_id=str(value["constraint_id"]),
            name=str(value["name"]),
            category=str(value["category"]),
            severity=severity,
            checker=str(value["checker"]),
            description=str(value.get("description", "")),
        )


class EEGConstitution:
    """Machine-readable EEG workflow rules and tool-state contracts."""

    def __init__(
        self,
        constraints: list[ConstraintDefinition],
        contracts: dict[str, ToolContract],
        *,
        version: str,
    ) -> None:
        identifiers = [item.constraint_id for item in constraints]
        if len(identifiers) != len(set(identifiers)):
            raise ConstitutionError("Constraint identifiers must be unique")
        self.constraints = {item.constraint_id: item for item in constraints}
        self.contracts = contracts
        self.version = version
        self.providers: dict[str, list[str]] = {}
        for tool_name, contract in contracts.items():
            for token in contract.produces:
                self.providers.setdefault(token, []).append(tool_name)

    @classmethod
    def load(
        cls,
        constitution_path: str | Path = DEFAULT_CONSTITUTION_PATH,
        tool_contracts_path: str | Path = DEFAULT_TOOL_CONTRACTS_PATH,
    ) -> "EEGConstitution":
        constitution_document = _read_json(constitution_path)
        contract_document = _read_json(tool_contracts_path)
        raw_constraints = constitution_document.get("constraints")
        raw_contracts = contract_document.get("tools")
        if not isinstance(raw_constraints, list):
            raise ConstitutionError("constitution.constraints must be a list")
        if not isinstance(raw_contracts, dict):
            raise ConstitutionError("tool registry tools must be an object")
        constraints = [ConstraintDefinition.from_dict(item) for item in raw_constraints]
        contracts = {
            str(name): ToolContract.from_dict(str(name), value)
            for name, value in raw_contracts.items()
        }
        return cls(
            constraints,
            contracts,
            version=str(constitution_document.get("version", "unknown")),
        )

    def definition(self, constraint_id: str) -> ConstraintDefinition:
        try:
            return self.constraints[constraint_id]
        except KeyError as exc:
            raise ConstitutionError(f"Unknown constraint identifier: {constraint_id}") from exc

    def contract(self, tool_name: str) -> ToolContract | None:
        return self.contracts.get(tool_name)

    def provider_for(self, token: str, agent: str) -> str | None:
        for tool_name in self.providers.get(token, []):
            contract = self.contracts[tool_name]
            if not contract.agents or agent in contract.agents:
                return tool_name
        return None


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _read_json(path: str | Path) -> dict[str, Any]:
    resolved = resolve_project_path(path)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConstitutionError(f"Constitution file does not exist: {resolved}") from exc
    except json.JSONDecodeError as exc:
        raise ConstitutionError(f"Invalid JSON in {resolved}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConstitutionError(f"Expected a JSON object in {resolved}")
    return value
