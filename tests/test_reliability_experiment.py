from __future__ import annotations

from collections import Counter

from brainagent.config import load_config
from brainagent.governance import IntentCoverageChecker, KingOnlyReviewer, RuleVerifierReviewer
from brainagent.reliability_experiment import (
    build_full_manifest,
    build_preflight_manifest,
    primary_key,
)
from brainagent.verifier import PrimeMinister

from conftest import PROJECT_ROOT


class _CoverageClient:
    def generate(self, messages, model, validator):
        return validator(
            {
                "covered": True,
                "missing_requirements": [],
                "reason": "No additional semantic omission found.",
                "confidence": 0.9,
            }
        )


class _OverreachingCoverageClient:
    def generate(self, messages, model, validator):
        return validator(
            {
                "covered": False,
                "missing_requirements": [
                    "channel information",
                    "sampling rate",
                    "verify file integrity",
                ],
                "reason": "Adds requirements not stated by the user.",
                "confidence": 0.95,
            }
        )


def _verifier() -> PrimeMinister:
    return PrimeMinister.from_config(load_config(PROJECT_ROOT / "config" / "default.yaml"))


def test_frozen_full_manifest_has_exact_protocol_distribution():
    manifest = build_full_manifest(
        PROJECT_ROOT / "benchmarks" / "brainagent_60_tasks.json",
        PROJECT_ROOT / "benchmarks" / "paper_subjects.json",
    )
    assert len(manifest) == 1000
    assert Counter(item["difficulty"] for item in manifest) == {
        "L1": 200,
        "L2": 400,
        "L3": 400,
    }
    assert Counter(item["seed"] for item in manifest) == {
        20260728: 600,
        20260729: 400,
    }


def test_preflight_is_20_instances_and_covers_both_datasets_and_levels():
    manifest = build_preflight_manifest(
        PROJECT_ROOT / "benchmarks" / "brainagent_60_tasks.json",
        PROJECT_ROOT / "benchmarks" / "paper_subjects.json",
    )
    assert len(manifest) == 20
    assert {item["difficulty"] for item in manifest} == {"L1", "L2", "L3"}
    assert {item["dataset"] for item in manifest} == {"ISRUC-I", "HMC"}


def test_primary_key_uses_the_five_frozen_fields():
    record = {
        "method": "king_only",
        "model_revision": "abc",
        "task_id": "L1_001",
        "subject_id": "ISRUC-I001",
        "seed": 20260728,
    }
    assert primary_key(record) == (
        "king_only",
        "abc",
        "L1_001",
        "ISRUC-I001",
        20260728,
    )


def test_rule_verifier_vetoes_but_does_not_repair():
    reviewer = RuleVerifierReviewer(_verifier())
    result = reviewer.review(
        "SleepAgent",
        "Generate a sleep report.",
        {"plan": [{"tool_name": "SleepReportGenerator", "tool_args": {}}]},
        {"loaded": False, "available_results": [], "sleep_stage_count": 0},
    )
    assert result.verdict == "VETO"
    assert result.repaired_plan == [{"tool_name": "SleepReportGenerator", "tool_args": {}}]
    assert result.repair_actions == []


def test_intent_checker_blocks_empty_plan_and_wrong_faa_agent():
    checker = IntentCoverageChecker(_CoverageClient(), "stub")
    empty = checker.check(
        "EmotionAgent",
        "Analyze mental workload.",
        [],
        {"available_results": []},
    )
    assert not empty["covered"]
    assert any("MentalWorkloadCalculator" in item for item in empty["missing_requirements"])
    wrong_agent = checker.check(
        "SleepAgent",
        "Calculate FAA alpha asymmetry.",
        [{"tool_name": "SleepStager", "tool_args": {}}],
        {"available_results": []},
    )
    assert not wrong_agent["covered"]
    assert any("EmotionAgent" in item for item in wrong_agent["missing_requirements"])


def test_intent_checker_discards_llm_requirements_not_grounded_in_task():
    checker = IntentCoverageChecker(_OverreachingCoverageClient(), "stub")
    result = checker.check(
        "EmotionAgent",
        "Load the EEG file.",
        [{"tool_name": "EEGFileLoader", "tool_args": {"file_path": "x.edf"}}],
        {
            "available_results": [],
            "original_user_query": "Load the EEG file.",
        },
    )
    assert result["covered"]
    assert result["missing_requirements"] == []
    assert result["raw_llm_missing"]


def test_king_only_preserves_candidate_without_review():
    plan = {"plan": [{"tool_name": "EEGFileLoader", "tool_args": {"file_path": "x.edf"}}]}
    result = KingOnlyReviewer().review("EmotionAgent", "Load EEG.", plan, {})
    assert result.verdict == "APPROVE"
    assert result.original_plan == result.repaired_plan
    assert result.method == "king_only"
