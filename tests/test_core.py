from __future__ import annotations

import pytest

from brainagent.registry import ToolError, registry
from brainagent.schemas import SchemaError, extract_json_object, validate_dispatch, validate_plan
from brainagent.state import SharedState


def test_schema_validation_and_json_extraction():
    value = extract_json_object('```json\n{"needs_dispatch": false, "direct_response": "ok", "task_queue": []}\n```')
    dispatch = validate_dispatch(value)
    assert dispatch["direct_response"] == "ok"
    with pytest.raises(SchemaError):
        validate_plan({"plan": [{"tool_name": "X", "tool_args": []}]})


def test_registry_has_exact_mvp_tools():
    assert set(registry.names) == {
        "EEGFileLoader",
        "EEGPreprocessor",
        "EEGPloter",
        "EEGFeatureAnalysis",
        "EEGQualityAssessor",
        "SleepStager",
        "SleepHypnogramsPloter",
        "SleepSlowWaveDetector",
        "SleepReportGenerator",
        "MentalWorkloadCalculator",
        "EmotionStabilityAnalyzer",
    }
    assert "SleepStager" not in {item["name"] for item in registry.schemas_for("EmotionAgent")}


def test_tool_access_control(test_config, eeg_file):
    state = SharedState.create(eeg_file, None, test_config)
    with pytest.raises(ToolError, match="not allowed"):
        registry.execute("EmotionAgent", "SleepStager", {}, state)


def test_input_path_is_restricted(test_config, eeg_file, tmp_path):
    state = SharedState.create(eeg_file, None, test_config)
    with pytest.raises(PermissionError):
        state.resolve_input_path(str(tmp_path / "other.fif"), "eeg")

