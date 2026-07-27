from __future__ import annotations

from brainagent.constitution import EEGConstitution
from brainagent.reliability import run_reliability_benchmark
from brainagent.verifier import PrimeMinister

from conftest import PROJECT_ROOT


def _verifier() -> PrimeMinister:
    return PrimeMinister(
        EEGConstitution.load(
            PROJECT_ROOT / "constraints" / "eeg_constitution_v0.1.json",
            PROJECT_ROOT / "constraints" / "tool_registry_v0.1.json",
        )
    )


def _loaded_state(channels: list[str] | None = None) -> dict:
    return {
        "loaded": True,
        "channels": channels or ["EEG Fpz-Cz", "EEG Pz-Oz", "F3", "F4"],
        "sampling_rate": 100.0,
        "duration_seconds": 300.0,
        "available_results": ["EEGFileLoader"],
        "sleep_stage_count": 0,
    }


def test_constitution_covers_every_runtime_tool():
    constitution = _verifier().constitution
    from brainagent.registry import registry

    assert set(constitution.contracts) == set(registry.names)
    assert len(constitution.constraints) >= 30


def test_missing_prerequisites_are_inserted_in_dependency_order():
    review = _verifier().review(
        "SleepAgent",
        "Generate a sleep report.",
        {"plan": [{"tool_name": "SleepReportGenerator", "tool_args": {}}]},
        {"loaded": False, "available_results": [], "sleep_stage_count": 0},
    )
    assert review.verdict == "AMEND"
    assert review.valid_after_repair
    assert [item["tool_name"] for item in review.repaired_plan] == [
        "EEGFileLoader",
        "SleepStager",
        "SleepReportGenerator",
    ]
    assert {item.constraint_id for item in review.violations} == {
        "C-STATE-001",
        "C-SLEEP-003",
    }


def test_alpha_waveform_receives_semantic_minimal_repair():
    review = _verifier().review(
        "EmotionAgent",
        "绘制 Alpha 波的时域活动。",
        {"plan": [{"tool_name": "EEGPloter", "tool_args": {"plot_type": "raw"}}]},
        _loaded_state(),
    )
    assert review.verdict == "AMEND"
    assert review.repair_cost == 1
    assert review.repaired_plan[0] == {
        "tool_name": "EEGPreprocessor",
        "tool_args": {"bandpass_range": [8.0, 13.0]},
    }


def test_unknown_tool_and_invalid_nyquist_are_vetoed():
    verifier = _verifier()
    unknown = verifier.review(
        "EmotionAgent",
        "Use a made-up tool.",
        {"plan": [{"tool_name": "AlphaMagicAnalyzer", "tool_args": {}}]},
        _loaded_state(),
    )
    assert unknown.verdict == "VETO"
    assert unknown.violations[0].constraint_id == "C-STR-001"

    nyquist = verifier.review(
        "EmotionAgent",
        "Filter 8 to 60 Hz.",
        {
            "plan": [
                {
                    "tool_name": "EEGPreprocessor",
                    "tool_args": {"bandpass_range": [8, 60]},
                }
            ]
        },
        _loaded_state(),
    )
    assert nyquist.verdict == "VETO"
    assert {item.constraint_id for item in nyquist.violations} == {"C-SIG-002"}


def test_v01_reliability_benchmark_is_self_consistent(tmp_path):
    summary = run_reliability_benchmark(
        _verifier(),
        PROJECT_ROOT / "benchmarks" / "eeg_workflow_reliability_v0.1.json",
        tmp_path / "summary.json",
    )
    assert summary["case_count"] == 24
    assert summary["verdict_accuracy"] == 1.0
    assert summary["constraint_detection_precision"] == 1.0
    assert summary["constraint_detection_recall"] == 1.0
    assert summary["repair_success_rate"] == 1.0
    assert summary["unnecessary_modification_rate"] == 0.0
    assert summary["false_veto_rate"] == 0.0
    assert summary["unsafe_admission_rate"] == 0.0
