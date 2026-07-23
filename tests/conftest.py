from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest

from brainagent.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def eeg_file(tmp_path: Path) -> Path:
    sfreq = 100.0
    duration = 300
    rng = np.random.default_rng(7)
    time = np.arange(int(sfreq * duration)) / sfreq
    data = np.vstack(
        [
            18e-6 * np.sin(2 * np.pi * 10 * time) + 5e-6 * rng.normal(size=len(time)),
            14e-6 * np.sin(2 * np.pi * 6 * time) + 5e-6 * rng.normal(size=len(time)),
            16e-6 * np.sin(2 * np.pi * 9.5 * time) + 5e-6 * rng.normal(size=len(time)),
            13e-6 * np.sin(2 * np.pi * 10.5 * time) + 5e-6 * rng.normal(size=len(time)),
        ]
    )
    n3 = (time >= 180) & (time < 240)
    data[:, n3] += 90e-6 * np.sin(2 * np.pi * time[n3])
    spindle = (time >= 125) & (time < 126.2)
    data[:, spindle] += 45e-6 * np.sin(2 * np.pi * 13 * time[spindle])
    arousal = (time >= 165) & (time < 169)
    data[:, arousal] += 70e-6 * np.sin(2 * np.pi * 20 * time[arousal])
    trough = int(150 * sfreq)
    data[:, trough : trough + int(0.25 * sfreq)] -= 130e-6
    data[:, trough + int(0.25 * sfreq) : trough + int(0.65 * sfreq)] += 90e-6
    info = mne.create_info(
        ["EEG Fpz-Cz", "EEG Pz-Oz", "F3", "F4"],
        sfreq,
        ch_types=["eeg", "eeg", "eeg", "eeg"],
    )
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(
        mne.Annotations(
            onset=[0, 60, 120, 180, 240],
            duration=[60, 60, 60, 60, 60],
            description=["Sleep stage W", "Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage R"],
        )
    )
    path = tmp_path / "synthetic_raw.fif"
    raw.save(path, overwrite=True, verbose=False)
    return path


@pytest.fixture()
def test_config(tmp_path: Path) -> dict:
    return load_config(
        PROJECT_ROOT / "config" / "default.yaml",
        overrides={
            "runtime": {"runs_dir": str(tmp_path / "runs"), "allowed_data_roots": [str(tmp_path)]},
            "rag": {"enabled": False, "knowledge_dir": str(tmp_path / "knowledge"), "index_dir": str(tmp_path / "indexes")},
            "tools": {
                "feature_max_samples": 30_000,
                "nonlinear_max_samples": 400,
                "workload_max_windows": 10,
            },
        },
    )


class EmptyRAG:
    def retrieve(self, query: str, agent: str):
        return []
