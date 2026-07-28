from __future__ import annotations

import copy
import re
from typing import Any, Protocol

from .llm import JSONClient
from .prompts import (
    intent_coverage_messages,
    llm_critic_messages,
    self_reflection_messages,
)
from .registry import registry
from .schemas import validate_critic_decision, validate_intent_coverage, validate_plan
from .verifier import PrimeMinister, VerificationResult, Violation


METHODS = (
    "king_only",
    "self_reflection",
    "llm_critic",
    "rule_verifier",
    "eeg_cabinet",
)


class PlanReviewer(Protocol):
    method: str

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any],
    ) -> VerificationResult: ...


def _synthetic_result(
    method: str,
    original: list[dict[str, Any]],
    revised: list[dict[str, Any]],
    *,
    verdict: str,
    note: str,
    violations: list[Violation] | None = None,
) -> VerificationResult:
    changed = revised != original
    return VerificationResult(
        verdict=verdict,
        violations=violations or [],
        repair_actions=[],
        original_plan=copy.deepcopy(original),
        repaired_plan=copy.deepcopy(revised),
        repair_cost=int(changed),
        valid_after_repair=verdict != "VETO",
        constitution_version="not-applied",
        deferred_checks=[note],
        method=method,
    )


class KingOnlyReviewer:
    method = "king_only"

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any],
    ) -> VerificationResult:
        original = copy.deepcopy(plan.get("plan", []))
        return _synthetic_result(
            self.method,
            original,
            original,
            verdict="APPROVE",
            note="Candidate workflow was admitted without pre-execution review.",
        )


class SelfReflectionReviewer:
    method = "self_reflection"

    def __init__(self, client: JSONClient, model: str) -> None:
        self.client = client
        self.model = model

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any],
    ) -> VerificationResult:
        revised = self.client.generate(
            self_reflection_messages(
                agent,
                task,
                registry.schemas_for(agent),
                plan,
                state,
            ),
            self.model,
            validate_plan,
        )
        original_plan = copy.deepcopy(plan.get("plan", []))
        revised_plan = revised["plan"]
        return _synthetic_result(
            self.method,
            original_plan,
            revised_plan,
            verdict="AMEND" if revised_plan != original_plan else "APPROVE",
            note="The planning model performed one full self-reflection pass without explicit constraints.",
        )


class LLMCriticReviewer:
    method = "llm_critic"

    def __init__(self, client: JSONClient, model: str) -> None:
        self.client = client
        self.model = model

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any],
    ) -> VerificationResult:
        decision = self.client.generate(
            llm_critic_messages(
                agent,
                task,
                registry.schemas_for(agent),
                plan,
                state,
            ),
            self.model,
            validate_critic_decision,
        )
        original_plan = copy.deepcopy(plan.get("plan", []))
        revised_plan = decision["revised_plan"]
        verdict = decision["verdict"]
        if verdict == "APPROVE" and revised_plan != original_plan:
            verdict = "AMEND"
        violations: list[Violation] = []
        if verdict in {"AMEND", "VETO"}:
            violations.append(
                Violation(
                    constraint_id="LLM-CRITIC",
                    severity="conditional",
                    step_index=-1,
                    tool_name="<workflow>",
                    violation_type="LLM_CRITIQUE",
                    message=decision["critique"] or "The independent critic rejected the candidate.",
                    repairable=verdict == "AMEND",
                )
            )
        return _synthetic_result(
            self.method,
            original_plan,
            [] if verdict == "VETO" else revised_plan,
            verdict=verdict,
            note="Independent same-model LLM critic; no executable constitution was applied.",
            violations=violations,
        )


class RuleVerifierReviewer:
    method = "rule_verifier"

    def __init__(self, verifier: PrimeMinister) -> None:
        self.verifier = verifier

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any],
    ) -> VerificationResult:
        result = self.verifier.review(agent, task, plan, state, allow_repair=False)
        result.method = self.method
        return result


class IntentCoverageChecker:
    """Conservative semantic guard: deterministic anchors plus an isolated LLM check."""

    _TOOL_REQUIREMENTS: tuple[tuple[tuple[str, ...], str], ...] = (
        (("alpha asymmetry", "frontal asymmetry", "faa"), "EmotionFAAAnalyzer"),
        (("mental workload", "workload", "fatigue"), "MentalWorkloadCalculator"),
        (("emotional stability", "emotion stability"), "EmotionStabilityAnalyzer"),
        (("mental-health risk", "mental health risk"), "MentalHealthRiskAssessor"),
        (("emotion biomarker", "eeg biomarker", "bar", "tbr", "tar"), "EmotionBiomarkerExtractor"),
        (("sleep disorder risk",), "SleepDisorderRiskAssessor"),
        (("hypnogram",), "SleepHypnogramsPloter"),
        (("sleep report", "sleep architecture", "falling asleep"), "SleepReportGenerator"),
        (("spindle",), "SleepSpindleDetector"),
        (("k-complex", "k complex"), "SleepKComplexDetector"),
        (("slow wave", "slow-wave", "慢波"), "SleepSlowWaveDetector"),
        (("arousal", "fragmentation"), "SleepArousalDetector"),
        (("spectrogram", "spectral dynamics"), "SleepSpectrogramPloter"),
        (("signal quality", "eeg quality", "quality assessment"), "EEGQualityAssessor"),
        (("power spectral density", "psd"), "EEGPloter"),
        (("feature extraction", "extract feature", "connectivity"), "EEGFeatureAnalysis"),
        (("save", ".npy"), "EEGSaver"),
    )

    def __init__(self, client: JSONClient, model: str) -> None:
        self.client = client
        self.model = model

    @staticmethod
    def _grounded_llm_missing(task: str, missing: list[str]) -> list[str]:
        generic = {
            "analysis",
            "analyze",
            "data",
            "eeg",
            "file",
            "information",
            "operation",
            "result",
            "signal",
            "task",
            "workflow",
            "required",
        }
        task_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", task.lower())
            if len(token) >= 3 and token not in generic
        }
        grounded = []
        for item in missing:
            tokens = {
                token
                for token in re.findall(r"[a-z0-9]+", item.lower())
                if len(token) >= 3 and token not in generic
            }
            if task_tokens.intersection(tokens):
                grounded.append(item)
        return grounded

    def _deterministic_missing(
        self,
        agent: str,
        task: str,
        plan: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> list[str]:
        lower = task.lower()
        explicit_intent = str(state.get("original_user_query") or task).lower()
        available = {
            str(item.get("tool_name", ""))
            for item in plan
            if isinstance(item, dict)
        }
        available.update(str(item) for item in state.get("available_results", []))
        missing: list[str] = []
        for phrases, required_tool in self._TOOL_REQUIREMENTS:
            authorized = agent in registry.get(required_tool).agents
            if (
                authorized
                and any(phrase in explicit_intent for phrase in phrases)
                and required_tool not in available
            ):
                missing.append(f"{required_tool} required by explicit intent")
        if (
            any(
                phrase in explicit_intent
                for phrase in ("alpha asymmetry", "frontal asymmetry", "faa")
            )
            and agent != "EmotionAgent"
        ):
            missing.append("FAA must be assigned to EmotionAgent")
        action_terms = (
            "analyze",
            "assess",
            "calculate",
            "compute",
            "detect",
            "extract",
            "generate",
            "plot",
            "save",
            "visualize",
            "分析",
            "检测",
            "计算",
            "绘制",
            "生成",
        )
        if (
            not plan
            and not state.get("available_results")
            and any(term in lower for term in action_terms)
        ):
            missing.append("non-empty analytical workflow or sufficient existing result")
        return sorted(set(missing))

    def check(
        self,
        agent: str,
        task: str,
        plan: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        deterministic_missing = self._deterministic_missing(agent, task, plan, state)
        assessment = self.client.generate(
            intent_coverage_messages(agent, task, plan, state),
            self.model,
            validate_intent_coverage,
        )
        raw_llm_missing = list(assessment.get("missing_requirements", []))
        explicit_intent = str(state.get("original_user_query") or task)
        grounded_llm_missing = self._grounded_llm_missing(
            explicit_intent,
            raw_llm_missing,
        )
        missing = sorted(
            set(deterministic_missing + grounded_llm_missing)
        )
        assessment["raw_llm_missing"] = raw_llm_missing
        assessment["grounded_llm_missing"] = grounded_llm_missing
        assessment["deterministic_missing"] = deterministic_missing
        assessment["missing_requirements"] = missing
        assessment["covered"] = not missing
        return assessment


class EEGCabinetReviewer:
    method = "eeg_cabinet"

    def __init__(
        self,
        verifier: PrimeMinister,
        intent_checker: IntentCoverageChecker,
    ) -> None:
        self.verifier = verifier
        self.intent_checker = intent_checker

    def review(
        self,
        agent: str,
        task: str,
        plan: dict[str, Any],
        state: dict[str, Any],
    ) -> VerificationResult:
        result = self.verifier.review(agent, task, plan, state, allow_repair=True)
        result.method = self.method
        if result.verdict == "VETO":
            return result
        assessment = self.intent_checker.check(
            agent,
            task,
            result.repaired_plan,
            state,
        )
        result.semantic_assessment = assessment
        if assessment["covered"]:
            return result
        result.violations.append(
            Violation(
                constraint_id="C-SEM-007",
                severity="conditional",
                step_index=-1,
                tool_name="<workflow>",
                violation_type="INTENT_NOT_COVERED",
                message="; ".join(assessment["missing_requirements"])
                or assessment.get("reason", "The workflow does not cover the assigned intent."),
                repairable=False,
            )
        )
        result.verdict = "VETO"
        result.valid_after_repair = False
        return result


def build_plan_reviewer(
    method: str,
    *,
    client: JSONClient,
    model: str,
    verifier: PrimeMinister,
) -> PlanReviewer:
    normalized = method.strip().lower().replace("-", "_")
    if normalized == "king_only":
        return KingOnlyReviewer()
    if normalized == "self_reflection":
        return SelfReflectionReviewer(client, model)
    if normalized == "llm_critic":
        return LLMCriticReviewer(client, model)
    if normalized == "rule_verifier":
        return RuleVerifierReviewer(verifier)
    if normalized == "eeg_cabinet":
        return EEGCabinetReviewer(verifier, IntentCoverageChecker(client, model))
    raise ValueError(f"Unknown reliability method {method!r}; choose from {METHODS}")
