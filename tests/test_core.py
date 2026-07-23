from __future__ import annotations

import json
from pathlib import Path

import pytest

from brainagent.registry import ToolError, registry
from brainagent.schemas import SchemaError, extract_json_object, validate_dispatch, validate_plan
from brainagent.state import SharedState

from conftest import PROJECT_ROOT


def test_schema_validation_and_json_extraction():
    value = extract_json_object('```json\n{"needs_dispatch": false, "direct_response": "ok", "task_queue": []}\n```')
    dispatch = validate_dispatch(value)
    assert dispatch["direct_response"] == "ok"
    assert extract_json_object('{=+}\\n</think>\\n```json\\n{"ok": true}\\n```') == {
        "ok": True
    }
    with pytest.raises(SchemaError):
        validate_plan({"plan": [{"tool_name": "X", "tool_args": []}]})


def test_registry_has_exact_paper_tools():
    assert set(registry.names) == {
        "EEGFileLoader",
        "EEGPreprocessor",
        "EEGSaver",
        "EEGPloter",
        "EEGFeatureAnalysis",
        "EEGQualityAssessor",
        "SleepStager",
        "SleepHypnogramsPloter",
        "SleepSpindleDetector",
        "SleepKComplexDetector",
        "SleepSlowWaveDetector",
        "SleepArousalDetector",
        "SleepSpectrogramPloter",
        "SleepDisorderRiskAssessor",
        "SleepReportGenerator",
        "EmotionFAAAnalyzer",
        "EmotionBiomarkerExtractor",
        "MentalWorkloadCalculator",
        "EmotionStabilityAnalyzer",
        "MentalHealthRiskAssessor",
    }
    assert "SleepStager" not in {item["name"] for item in registry.schemas_for("EmotionAgent")}


def test_constrained_tool_arguments_expose_json_enums():
    schemas = {item["name"]: item for item in registry.schemas_for("EmotionAgent")}
    feature = schemas["EEGFeatureAnalysis"]["parameters"]["properties"]
    plot = schemas["EEGPloter"]["parameters"]["properties"]
    assert feature["feature_type"]["enum"] == [
        "time_domain",
        "freq_domain",
        "nonlinear",
        "connectivity",
        "all",
    ]
    assert plot["plot_type"]["enum"] == ["raw", "average", "psd", "connectivity"]


def test_full_benchmark_has_20_cases_per_level_and_known_tools():
    cases = json.loads(
        (PROJECT_ROOT / "benchmarks" / "brainagent_60_tasks.json").read_text(encoding="utf-8")
    )
    assert len(cases) == 60
    assert {
        level: sum(case["difficulty"] == level for case in cases)
        for level in ("L1", "L2", "L3")
    } == {"L1": 20, "L2": 20, "L3": 20}
    for case in cases:
        assert set(case["ground_truth"]["must_have_tools"]) <= set(registry.names)
        assert case["expected_tool_order"] == case["ground_truth"]["must_have_tools"]


def test_tool_access_control(test_config, eeg_file):
    state = SharedState.create(eeg_file, None, test_config)
    with pytest.raises(ToolError, match="not allowed"):
        registry.execute("EmotionAgent", "SleepStager", {}, state)


def test_input_path_is_restricted(test_config, eeg_file, tmp_path):
    state = SharedState.create(eeg_file, None, test_config)
    with pytest.raises(PermissionError):
        state.resolve_input_path(str(tmp_path / "other.fif"), "eeg")
