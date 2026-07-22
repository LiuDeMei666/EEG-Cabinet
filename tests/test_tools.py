from __future__ import annotations

from pathlib import Path

from brainagent.registry import registry
from brainagent.state import SharedState


def test_general_tools_create_features_and_artifact(test_config, eeg_file):
    state = SharedState.create(eeg_file, None, test_config)
    loaded = registry.execute("EmotionAgent", "EEGFileLoader", {"file_path": eeg_file.name}, state)
    assert loaded["sampling_rate"] == 100.0
    quality = registry.execute("EmotionAgent", "EEGQualityAssessor", {}, state)
    assert 0 <= quality["quality_score"] <= 100
    processed = registry.execute(
        "EmotionAgent",
        "EEGPreprocessor",
        {"start_time": 0, "end_time": 30, "bandpass_range": [0.5, 30]},
        state,
    )
    assert processed["duration_seconds"] < 31
    features = registry.execute(
        "EmotionAgent", "EEGFeatureAnalysis", {"feature_type": "freq_domain"}, state
    )
    assert "freq_domain" in features
    plot = registry.execute("EmotionAgent", "EEGPloter", {"plot_type": "psd"}, state)
    assert Path(plot["artifact"]).is_file()


def test_sleep_tools_use_annotations(test_config, eeg_file):
    state = SharedState.create(eeg_file, None, test_config)
    registry.execute("SleepAgent", "EEGFileLoader", {"file_path": eeg_file.name}, state)
    stages = registry.execute("SleepAgent", "SleepStager", {}, state)
    assert stages["source"] == "annotation"
    assert stages["counts"]["N3"] == 2
    hypnogram = registry.execute("SleepAgent", "SleepHypnogramsPloter", {}, state)
    assert Path(hypnogram["artifact"]).is_file()
    slow = registry.execute("SleepAgent", "SleepSlowWaveDetector", {}, state)
    assert slow["count"] > 0
    report = registry.execute("SleepAgent", "SleepReportGenerator", {}, state)
    assert report["total_sleep_time_minutes"] == 4.0
    assert report["sleep_efficiency_percent"] == 80.0


def test_emotion_tools_are_deterministic(test_config, eeg_file):
    state = SharedState.create(eeg_file, None, test_config)
    registry.execute("EmotionAgent", "EEGFileLoader", {"file_path": eeg_file.name}, state)
    workload = registry.execute("EmotionAgent", "MentalWorkloadCalculator", {}, state)
    stability = registry.execute("EmotionAgent", "EmotionStabilityAnalyzer", {}, state)
    assert workload["window_seconds"] == 30
    assert workload["fatigue_trend"] in {"elevated", "stable", "decreased"}
    assert 0 < stability["stability_score"] <= 100
    assert stability["notice"].startswith("Research-use")

