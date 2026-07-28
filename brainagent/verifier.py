from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .constitution import (
    DEFAULT_CONSTITUTION_PATH,
    DEFAULT_TOOL_CONTRACTS_PATH,
    EEGConstitution,
    ToolContract,
    resolve_project_path,
)
from .registry import ToolRegistry, registry


@dataclass
class Violation:
    constraint_id: str
    severity: str
    step_index: int
    tool_name: str
    violation_type: str
    message: str
    repairable: bool


@dataclass
class RepairAction:
    operation: str
    target_step: int
    details: dict[str, Any]
    cost: int


@dataclass
class VerificationResult:
    verdict: str
    violations: list[Violation]
    repair_actions: list[RepairAction]
    original_plan: list[dict[str, Any]]
    repaired_plan: list[dict[str, Any]]
    repair_cost: int
    valid_after_repair: bool
    constitution_version: str
    deferred_checks: list[str] = field(default_factory=list)
    method: str = "eeg_cabinet"
    semantic_assessment: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "violations": [asdict(item) for item in self.violations],
            "repair_actions": [asdict(item) for item in self.repair_actions],
            "original_plan": self.original_plan,
            "repaired_plan": self.repaired_plan,
            "repair_cost": self.repair_cost,
            "valid_after_repair": self.valid_after_repair,
            "constitution_version": self.constitution_version,
            "deferred_checks": self.deferred_checks,
            "method": self.method,
            "semantic_assessment": self.semantic_assessment,
        }


@dataclass
class _AbstractState:
    tokens: set[str]
    channels: list[str]
    sampling_rate: float | None
    duration_seconds: float | None

    def copy(self) -> "_AbstractState":
        return _AbstractState(
            tokens=set(self.tokens),
            channels=list(self.channels),
            sampling_rate=self.sampling_rate,
            duration_seconds=self.duration_seconds,
        )


class PrimeMinister:
    """Independent execution gate for BrainAgent-generated EEG workflows."""

    def __init__(
        self,
        constitution: EEGConstitution,
        *,
        tool_registry: ToolRegistry = registry,
        repair_weights: dict[str, int] | None = None,
    ) -> None:
        self.constitution = constitution
        self.tool_registry = tool_registry
        self.repair_weights = {
            "INSERT": 1,
            "DELETE": 1,
            "UPDATE_ARGUMENT": 1,
            "REORDER": 2,
            "REPLACE": 2,
            **(repair_weights or {}),
        }

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        tool_registry: ToolRegistry = registry,
    ) -> "PrimeMinister":
        governance = config.get("governance", {})
        constitution_path = governance.get(
            "constitution_path", str(DEFAULT_CONSTITUTION_PATH)
        )
        contracts_path = governance.get(
            "tool_registry_path", str(DEFAULT_TOOL_CONTRACTS_PATH)
        )
        constitution = EEGConstitution.load(
            resolve_project_path(constitution_path),
            resolve_project_path(contracts_path),
        )
        return cls(
            constitution,
            tool_registry=tool_registry,
            repair_weights={
                str(key).upper(): int(value)
                for key, value in governance.get("repair_weights", {}).items()
            },
        )

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any] | None = None,
        *,
        allow_repair: bool = True,
    ) -> VerificationResult:
        original = copy.deepcopy(plan.get("plan", []))
        initial = self._initial_state(state or {})
        repaired, violations, actions, deferred = self._evaluate(
            agent, task, original, initial.copy(), repair=allow_repair
        )
        _, remaining, _, final_deferred = self._evaluate(
            agent, task, repaired, initial.copy(), repair=False
        )
        blocking = [item for item in remaining if item.severity in {"hard", "conditional"}]
        valid_after_repair = not blocking
        if blocking:
            verdict = "VETO"
        elif actions:
            verdict = "AMEND"
        else:
            verdict = "APPROVE"
        return VerificationResult(
            verdict=verdict,
            violations=violations,
            repair_actions=actions,
            original_plan=original,
            repaired_plan=repaired,
            repair_cost=sum(item.cost for item in actions),
            valid_after_repair=valid_after_repair,
            constitution_version=self.constitution.version,
            deferred_checks=sorted(set(deferred + final_deferred)),
            method="eeg_cabinet" if allow_repair else "rule_verifier",
        )

    def _evaluate(
        self,
        agent: str,
        task: str,
        plan: list[dict[str, Any]],
        state: _AbstractState,
        *,
        repair: bool,
    ) -> tuple[
        list[dict[str, Any]],
        list[Violation],
        list[RepairAction],
        list[str],
    ]:
        candidate: list[dict[str, Any]] = []
        violations: list[Violation] = []
        actions: list[RepairAction] = []
        deferred: list[str] = []
        for step_index, raw_call in enumerate(plan):
            call = copy.deepcopy(raw_call)
            tool_name = str(call.get("tool_name", "")).strip()
            arguments = call.get("tool_args", {})
            if tool_name not in self.tool_registry.names:
                violations.append(
                    self._violation(
                        "C-STR-001",
                        step_index,
                        tool_name or "<missing>",
                        "UNKNOWN_TOOL",
                        f"Tool {tool_name!r} is not registered.",
                        False,
                    )
                )
                candidate.append(call)
                continue
            spec = self.tool_registry.get(tool_name)
            contract = self.constitution.contract(tool_name)
            if contract is None:
                violations.append(
                    self._violation(
                        "C-STR-006",
                        step_index,
                        tool_name,
                        "MISSING_TOOL_CONTRACT",
                        f"No EEG-Cabinet contract is registered for {tool_name}.",
                        False,
                    )
                )
                candidate.append(call)
                continue
            if agent not in spec.agents or (contract.agents and agent not in contract.agents):
                violations.append(
                    self._violation(
                        "C-STR-002",
                        step_index,
                        tool_name,
                        "UNAUTHORIZED_TOOL",
                        f"{agent} is not authorized to call {tool_name}.",
                        False,
                    )
                )

            fixed_arguments, argument_violations, argument_actions = self._check_arguments(
                step_index,
                tool_name,
                arguments,
                contract,
                spec.schema(),
                repair=repair,
            )
            violations.extend(argument_violations)
            actions.extend(argument_actions)
            call["tool_args"] = fixed_arguments

            for token in contract.requires:
                self._ensure_token(
                    token,
                    agent,
                    step_index,
                    tool_name,
                    state,
                    candidate,
                    violations,
                    actions,
                    repair=repair,
                    chain=set(),
                )
            if contract.requires_any and contract.requires_any_count:
                available = sum(token in state.tokens for token in contract.requires_any)
                for token in contract.requires_any:
                    if available >= contract.requires_any_count:
                        break
                    if token in state.tokens:
                        continue
                    before = len(state.tokens)
                    self._ensure_token(
                        token,
                        agent,
                        step_index,
                        tool_name,
                        state,
                        candidate,
                        violations,
                        actions,
                        repair=repair,
                        chain=set(),
                    )
                    if token in state.tokens and len(state.tokens) > before:
                        available += 1

            fixed_arguments, domain_violations, domain_actions, domain_deferred = (
                self._check_domain_conditions(
                    step_index,
                    tool_name,
                    fixed_arguments,
                    state,
                    repair=repair,
                )
            )
            violations.extend(domain_violations)
            actions.extend(domain_actions)
            deferred.extend(domain_deferred)
            call["tool_args"] = fixed_arguments
            candidate.append(call)
            self._apply_contract(state, contract, fixed_arguments)

        candidate, semantic_violations, semantic_actions = self._check_alpha_semantics(
            task,
            candidate,
            repair=repair,
        )
        violations.extend(semantic_violations)
        actions.extend(semantic_actions)
        return candidate, violations, actions, deferred

    def _ensure_token(
        self,
        token: str,
        agent: str,
        step_index: int,
        consumer: str,
        state: _AbstractState,
        candidate: list[dict[str, Any]],
        violations: list[Violation],
        actions: list[RepairAction],
        *,
        repair: bool,
        chain: set[str],
    ) -> None:
        if token in state.tokens:
            return
        if token in chain:
            violations.append(
                self._violation(
                    "C-STR-007",
                    step_index,
                    consumer,
                    "CYCLIC_DEPENDENCY",
                    f"Dependency cycle detected while resolving {token}.",
                    False,
                )
            )
            return
        constraint_id = (
            "C-STATE-001"
            if token == "eeg_loaded"
            else "C-SLEEP-003"
            if token == "sleep_stages"
            else "C-STATE-004"
        )
        provider = self.constitution.provider_for(token, agent)
        repairable = bool(repair and provider)
        violations.append(
            self._violation(
                constraint_id,
                step_index,
                consumer,
                "MISSING_PREREQUISITE",
                f"{consumer} requires state {token!r}.",
                repairable,
            )
        )
        if not repairable or provider is None:
            return
        provider_contract = self.constitution.contract(provider)
        if provider_contract is None:
            return
        schema = self.tool_registry.get(provider).schema()
        if schema["parameters"].get("required"):
            return
        next_chain = set(chain)
        next_chain.add(token)
        for required in provider_contract.requires:
            self._ensure_token(
                required,
                agent,
                step_index,
                provider,
                state,
                candidate,
                violations,
                actions,
                repair=repair,
                chain=next_chain,
            )
        if any(
            item.severity in {"hard", "conditional"}
            and not item.repairable
            and item.step_index == step_index
            for item in violations
        ):
            return
        inserted = {"tool_name": provider, "tool_args": {}}
        candidate.append(inserted)
        actions.append(
            self._action(
                "INSERT",
                step_index,
                {
                    "inserted_tool": provider,
                    "before_tool": consumer,
                    "provides": token,
                },
            )
        )
        self._apply_contract(state, provider_contract, {})

    def _check_arguments(
        self,
        step_index: int,
        tool_name: str,
        arguments: Any,
        contract: ToolContract,
        schema: dict[str, Any],
        *,
        repair: bool,
    ) -> tuple[dict[str, Any], list[Violation], list[RepairAction]]:
        violations: list[Violation] = []
        actions: list[RepairAction] = []
        if not isinstance(arguments, dict):
            return (
                {},
                [
                    self._violation(
                        "C-STR-004",
                        step_index,
                        tool_name,
                        "INVALID_ARGUMENT_OBJECT",
                        "Tool arguments must be a JSON object.",
                        False,
                    )
                ],
                [],
            )
        fixed = copy.deepcopy(arguments)
        for alias, canonical in contract.argument_aliases.items():
            if alias not in fixed:
                continue
            can_repair = repair and canonical not in fixed
            violations.append(
                self._violation(
                    "C-STR-003",
                    step_index,
                    tool_name,
                    "ARGUMENT_ALIAS",
                    f"{alias!r} is not valid for {tool_name}; expected {canonical!r}.",
                    can_repair,
                )
            )
            if can_repair:
                fixed[canonical] = fixed.pop(alias)
                actions.append(
                    self._action(
                        "UPDATE_ARGUMENT",
                        step_index,
                        {"tool": tool_name, "from": alias, "to": canonical},
                    )
                )

        parameter_schema = schema.get("parameters", {})
        properties = parameter_schema.get("properties", {})
        unknown = sorted(set(fixed) - set(properties))
        for name in unknown:
            violations.append(
                self._violation(
                    "C-STR-003",
                    step_index,
                    tool_name,
                    "UNKNOWN_ARGUMENT",
                    f"Argument {name!r} is not declared by {tool_name}.",
                    False,
                )
            )
        for name in parameter_schema.get("required", []):
            if name not in fixed:
                violations.append(
                    self._violation(
                        "C-STR-005",
                        step_index,
                        tool_name,
                        "MISSING_REQUIRED_ARGUMENT",
                        f"Required argument {name!r} is missing.",
                        False,
                    )
                )
        for name, value in list(fixed.items()):
            expected = properties.get(name)
            if not expected:
                continue
            if not self._matches_schema(value, expected):
                coerced, changed = self._coerce_value(value, expected)
                can_repair = repair and changed and self._matches_schema(coerced, expected)
                violations.append(
                    self._violation(
                        "C-STR-004",
                        step_index,
                        tool_name,
                        "ARGUMENT_TYPE_OR_ENUM",
                        f"Argument {name!r} does not satisfy {expected}.",
                        can_repair,
                    )
                )
                if can_repair:
                    fixed[name] = coerced
                    actions.append(
                        self._action(
                            "UPDATE_ARGUMENT",
                            step_index,
                            {
                                "tool": tool_name,
                                "argument": name,
                                "from": value,
                                "to": coerced,
                            },
                        )
                    )
        return fixed, violations, actions

    def _check_domain_conditions(
        self,
        step_index: int,
        tool_name: str,
        arguments: dict[str, Any],
        state: _AbstractState,
        *,
        repair: bool,
    ) -> tuple[dict[str, Any], list[Violation], list[RepairAction], list[str]]:
        fixed = copy.deepcopy(arguments)
        violations: list[Violation] = []
        actions: list[RepairAction] = []
        deferred: list[str] = []
        if tool_name == "EEGPreprocessor":
            band = fixed.get("bandpass_range")
            if isinstance(band, list) and len(band) == 2 and all(
                isinstance(item, (int, float)) and not isinstance(item, bool) for item in band
            ):
                low, high = map(float, band)
                if low > high and repair:
                    fixed["bandpass_range"] = [high, low]
                    violations.append(
                        self._violation(
                            "C-SIG-001",
                            step_index,
                            tool_name,
                            "REVERSED_BANDPASS",
                            "Bandpass cutoffs are reversed.",
                            True,
                        )
                    )
                    actions.append(
                        self._action(
                            "UPDATE_ARGUMENT",
                            step_index,
                            {
                                "tool": tool_name,
                                "argument": "bandpass_range",
                                "from": band,
                                "to": [high, low],
                            },
                        )
                    )
                    low, high = high, low
                elif not 0 <= low < high:
                    violations.append(
                        self._violation(
                            "C-SIG-001",
                            step_index,
                            tool_name,
                            "INVALID_BANDPASS_ORDER",
                            "Bandpass must satisfy 0 <= low < high.",
                            False,
                        )
                    )
                if state.sampling_rate is not None and high >= state.sampling_rate / 2:
                    violations.append(
                        self._violation(
                            "C-SIG-002",
                            step_index,
                            tool_name,
                            "NYQUIST_VIOLATION",
                            f"{high:g} Hz is not below the {state.sampling_rate / 2:g} Hz Nyquist limit.",
                            False,
                        )
                    )
                elif state.sampling_rate is None:
                    deferred.append("C-SIG-002: sampling rate unavailable before data loading")
                target_rate = fixed.get("resampling_rate")
                if isinstance(target_rate, int) and high >= target_rate / 2:
                    violations.append(
                        self._violation(
                            "C-SIG-003",
                            step_index,
                            tool_name,
                            "RESAMPLING_BAND_MISMATCH",
                            f"Resampling to {target_rate} Hz cannot preserve a {high:g} Hz upper cutoff.",
                            False,
                        )
                    )
            elif band is not None:
                violations.append(
                    self._violation(
                        "C-SIG-001",
                        step_index,
                        tool_name,
                        "INVALID_BANDPASS_SHAPE",
                        "bandpass_range must contain exactly two numeric cutoffs.",
                        False,
                    )
                )

            start = fixed.get("start_time")
            end = fixed.get("end_time")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                if start > end and repair:
                    fixed["start_time"], fixed["end_time"] = end, start
                    violations.append(
                        self._violation(
                            "C-SIG-004",
                            step_index,
                            tool_name,
                            "REVERSED_CROP",
                            "Crop start and end times are reversed.",
                            True,
                        )
                    )
                    actions.append(
                        self._action(
                            "UPDATE_ARGUMENT",
                            step_index,
                            {
                                "tool": tool_name,
                                "arguments": ["start_time", "end_time"],
                                "from": [start, end],
                                "to": [end, start],
                            },
                        )
                    )
                    start, end = end, start
                elif start >= end or start < 0:
                    violations.append(
                        self._violation(
                            "C-SIG-004",
                            step_index,
                            tool_name,
                            "INVALID_CROP_ORDER",
                            "Crop times must satisfy 0 <= start < end.",
                            False,
                        )
                    )
                if state.duration_seconds is not None and end > state.duration_seconds:
                    violations.append(
                        self._violation(
                            "C-SIG-005",
                            step_index,
                            tool_name,
                            "CROP_OUT_OF_RANGE",
                            f"Crop end {end:g}s exceeds duration {state.duration_seconds:g}s.",
                            False,
                        )
                    )
                elif state.duration_seconds is None:
                    deferred.append("C-SIG-005: duration unavailable before data loading")

            selected = fixed.get("channels_to_include")
            if isinstance(selected, list) and state.channels:
                missing = [name for name in selected if not self._channel_matches(name, state.channels)]
                if missing:
                    violations.append(
                        self._violation(
                            "C-STATE-002",
                            step_index,
                            tool_name,
                            "MISSING_CHANNEL",
                            f"Requested channels are unavailable: {missing}.",
                            False,
                        )
                    )
            elif isinstance(selected, list) and not state.channels:
                deferred.append("C-STATE-002: channel list unavailable before data loading")
            if fixed.get("apply_ica") is True and state.channels:
                if not any("eog" in name.lower() for name in state.channels):
                    violations.append(
                        self._violation(
                            "C-SIG-006",
                            step_index,
                            tool_name,
                            "ICA_REQUIRES_EOG",
                            "Automatic ICA artifact removal requires an EOG channel.",
                            False,
                        )
                    )
            elif fixed.get("apply_ica") is True:
                deferred.append("C-SIG-006: channel types unavailable before data loading")

        connectivity = (
            tool_name == "EEGFeatureAnalysis"
            and fixed.get("feature_type", "all") in {"connectivity", "all"}
        ) or (tool_name == "EEGPloter" and fixed.get("plot_type", "raw") == "connectivity")
        if connectivity and state.channels and len(state.channels) < 2:
            violations.append(
                self._violation(
                    "C-STATE-003",
                    step_index,
                    tool_name,
                    "INSUFFICIENT_CHANNELS",
                    "Connectivity analysis requires at least two available channels.",
                    False,
                )
            )
        elif connectivity and not state.channels:
            deferred.append("C-STATE-003: channel count unavailable before data loading")

        if tool_name == "EmotionFAAAnalyzer" and state.channels:
            requested = [fixed.get("left_ch"), fixed.get("right_ch")]
            missing = [
                name
                for name in requested
                if isinstance(name, str) and not self._channel_matches(name, state.channels)
            ]
            if missing:
                violations.append(
                    self._violation(
                        "C-STATE-002",
                        step_index,
                        tool_name,
                        "MISSING_CHANNEL",
                        f"FAA channels are unavailable: {missing}.",
                        False,
                    )
                )
        return fixed, violations, actions, deferred

    def _check_alpha_semantics(
        self,
        task: str,
        plan: list[dict[str, Any]],
        *,
        repair: bool,
    ) -> tuple[list[dict[str, Any]], list[Violation], list[RepairAction]]:
        lower = task.lower()
        alpha_requested = (
            "alpha" in lower
            or "α" in lower
            or "8-13" in lower
            or "8–13" in lower
            or "8 至 13" in lower
        )
        if not alpha_requested:
            return plan, [], []
        target_index = next(
            (
                index
                for index, call in enumerate(plan)
                if (
                    call.get("tool_name") == "EEGPloter"
                    and call.get("tool_args", {}).get("plot_type", "raw") in {"raw", "average"}
                )
                or call.get("tool_name") == "EEGSaver"
            ),
            None,
        )
        if target_index is None:
            return plan, [], []
        exact_filter = any(
            call.get("tool_name") == "EEGPreprocessor"
            and self._is_alpha_band(call.get("tool_args", {}).get("bandpass_range"))
            for call in plan[:target_index]
        )
        if exact_filter:
            return plan, [], []
        violation = self._violation(
            "C-SEM-001",
            target_index,
            str(plan[target_index].get("tool_name")),
            "MISSING_ALPHA_ISOLATION",
            "Alpha-band waveform export or time-domain visualization requires 8-13 Hz isolation.",
            repair,
        )
        if not repair:
            return plan, [violation], []
        repaired = copy.deepcopy(plan)
        inserted = {
            "tool_name": "EEGPreprocessor",
            "tool_args": {"bandpass_range": [8.0, 13.0]},
        }
        repaired.insert(target_index, inserted)
        action = self._action(
            "INSERT",
            target_index,
            {
                "inserted_tool": "EEGPreprocessor",
                "before_tool": plan[target_index].get("tool_name"),
                "arguments": {"bandpass_range": [8.0, 13.0]},
                "reason": "alpha_waveform_semantics",
            },
        )
        return repaired, [violation], [action]

    def _apply_contract(
        self,
        state: _AbstractState,
        contract: ToolContract,
        arguments: dict[str, Any],
    ) -> None:
        state.tokens.difference_update(contract.invalidates)
        state.tokens.update(contract.produces)
        if contract.name == "EEGPreprocessor":
            selected = arguments.get("channels_to_include")
            if isinstance(selected, list) and selected:
                state.channels = [str(item) for item in selected]
            rate = arguments.get("resampling_rate")
            if isinstance(rate, int) and rate > 0:
                state.sampling_rate = float(rate)
            start = arguments.get("start_time")
            end = arguments.get("end_time")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                state.duration_seconds = float(end) - float(start)

    def _initial_state(self, summary: dict[str, Any]) -> _AbstractState:
        tokens: set[str] = set()
        if summary.get("loaded"):
            tokens.update(
                {"eeg_loaded", "channels_available", "sampling_rate_known", "duration_known"}
            )
        if int(summary.get("sleep_stage_count") or 0) > 0:
            tokens.update({"sleep_stages", "SleepStager"})
        tokens.update(str(item) for item in summary.get("available_results", []))
        sampling_rate = summary.get("sampling_rate")
        duration = summary.get("duration_seconds")
        return _AbstractState(
            tokens=tokens,
            channels=[str(item) for item in summary.get("channels", [])],
            sampling_rate=float(sampling_rate) if sampling_rate is not None else None,
            duration_seconds=float(duration) if duration is not None else None,
        )

    def _violation(
        self,
        constraint_id: str,
        step_index: int,
        tool_name: str,
        violation_type: str,
        message: str,
        repairable: bool,
    ) -> Violation:
        definition = self.constitution.definition(constraint_id)
        return Violation(
            constraint_id=constraint_id,
            severity=definition.severity,
            step_index=step_index,
            tool_name=tool_name,
            violation_type=violation_type,
            message=message,
            repairable=repairable,
        )

    def _action(
        self,
        operation: str,
        target_step: int,
        details: dict[str, Any],
    ) -> RepairAction:
        normalized = operation.upper()
        return RepairAction(
            operation=normalized,
            target_step=target_step,
            details=details,
            cost=int(self.repair_weights.get(normalized, 1)),
        )

    @staticmethod
    def _matches_schema(value: Any, schema: dict[str, Any]) -> bool:
        expected = schema.get("type")
        valid = {
            "boolean": isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "string": isinstance(value, str),
            "array": isinstance(value, list),
        }.get(expected, True)
        if not valid:
            return False
        if "enum" in schema and value not in schema["enum"]:
            return False
        if expected == "array" and "items" in schema:
            return all(PrimeMinister._matches_schema(item, schema["items"]) for item in value)
        return True

    @staticmethod
    def _coerce_value(value: Any, schema: dict[str, Any]) -> tuple[Any, bool]:
        if "enum" in schema and isinstance(value, str):
            for option in schema["enum"]:
                if isinstance(option, str) and value.lower() == option.lower():
                    return option, option != value
        expected = schema.get("type")
        if isinstance(value, str):
            stripped = value.strip()
            try:
                if expected == "integer":
                    return int(stripped), True
                if expected == "number":
                    return float(stripped), True
                if expected == "boolean" and stripped.lower() in {"true", "false"}:
                    return stripped.lower() == "true", True
            except ValueError:
                pass
        return value, False

    @staticmethod
    def _channel_matches(requested: Any, available: list[str]) -> bool:
        token = str(requested).strip().lower()
        exact = [name for name in available if name.lower() == token]
        if exact:
            return True
        partial = [name for name in available if token in name.lower() or name.lower() in token]
        return len(partial) == 1

    @staticmethod
    def _is_alpha_band(value: Any) -> bool:
        if not isinstance(value, list) or len(value) != 2:
            return False
        try:
            low, high = map(float, value)
        except (TypeError, ValueError):
            return False
        return abs(low - 8.0) < 1e-6 and abs(high - 13.0) < 1e-6
