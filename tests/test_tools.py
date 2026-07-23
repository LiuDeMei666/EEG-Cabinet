from __future__ import annotations

from pathlib import Path

import mne
import numpy as np

from brainagent.registry import registry
from brainagent.signal import eeg_data
from brainagent.state import SharedState
from brainagent.tools import _matching_channels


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
    saved = registry.execute(
        "EmotionAgent",
        "EEGSaver",
        {"save_path_file": "test.npy", "slice_duration": 30},
        state,
    )
    assert Path(saved["artifact"]).is_file()


def test_efficiency_sampling_preserves_contiguous_timebase():
    raw = mne.io.RawArray(
        np.arange(10, dtype=float)[None, :],
        mne.create_info(["C3"], sfreq=100.0, ch_types=["eeg"]),
        verbose=False,
    )
    data, names, sfreq, sampled = eeg_data(raw, max_samples=4)
    assert sampled is True
    assert names == ["C3"]
    assert sfreq == 100.0
    assert data.tolist() == [[3.0, 4.0, 5.0, 6.0]]


def test_partial_channel_matching_prioritizes_eeg_over_misc():
    raw = mne.io.RawArray(
        np.zeros((4, 10)),
        mne.create_info(
            ["C3-A2", "DC3", "O2-A1", "SaO2"],
            sfreq=100.0,
            ch_types=["eeg", "misc", "eeg", "misc"],
        ),
        verbose=False,
    )
    assert _matching_channels(raw, ["C3", "O2"]) == ["C3-A2", "O2-A1"]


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
    spindle = registry.execute("SleepAgent", "SleepSpindleDetector", {}, state)
    k_complex = registry.execute(
        "SleepAgent", "SleepKComplexDetector", {"plot_k_complex": True}, state
    )
    arousal = registry.execute("SleepAgent", "SleepArousalDetector", {}, state)
    spectrogram = registry.execute("SleepAgent", "SleepSpectrogramPloter", {}, state)
    assert spindle["count"] >= 0
    assert k_complex["count"] >= 0
    assert arousal["count"] >= 0
    assert Path(k_complex["artifact"]).is_file()
    assert Path(spectrogram["artifact"]).is_file()
    risks = registry.execute("SleepAgent", "SleepDisorderRiskAssessor", {}, state)
    assert set(risks["risks"]) == {
        "insomnia",
        "apnea_eeg_proxy",
        "narcolepsy_proxy",
        "deep_sleep_deficit",
        "neurodegeneration_proxy",
    }
    report = registry.execute("SleepAgent", "SleepReportGenerator", {}, state)
    assert report["total_sleep_time_minutes"] == 4.0
    assert report["sleep_efficiency_percent"] == 80.0


def test_emotion_tools_are_deterministic(test_config, eeg_file):
    state = SharedState.create(eeg_file, None, test_config)
    registry.execute("EmotionAgent", "EEGFileLoader", {"file_path": eeg_file.name}, state)
    workload = registry.execute("EmotionAgent", "MentalWorkloadCalculator", {}, state)
    stability = registry.execute("EmotionAgent", "EmotionStabilityAnalyzer", {}, state)
    faa = registry.execute(
        "EmotionAgent",
        "EmotionFAAAnalyzer",
        {"left_ch": "F3", "right_ch": "F4"},
        state,
    )
    biomarkers = registry.execute("EmotionAgent", "EmotionBiomarkerExtractor", {}, state)
    risks = registry.execute("EmotionAgent", "MentalHealthRiskAssessor", {}, state)
    assert workload["window_seconds"] == 30
    assert workload["fatigue_trend"] in {"elevated", "stable", "decreased"}
    assert 0 < stability["stability_score"] <= 100
    assert stability["notice"].startswith("Research-use")
    assert faa["left_channel"] == "F3"
    assert biomarkers["alpha_peak_frequency_hz"] > 0
    assert set(risks["risks"]) == {"depression", "anxiety", "burnout"}
