from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
from scipy import signal as sp_signal

from .registry import registry
from .schemas import sanitize
from .signal import (
    BANDS,
    approximate_entropy,
    channel_records,
    eeg_data,
    eeg_indices,
    higuchi_fd,
    lempel_ziv_complexity,
    normalize_channel,
    sample_entropy,
    spectral_features,
    time_features,
    welch_psd,
)
from .sleep_model import load_sleep_model
from .state import SharedState


ALL_AGENTS = {"SleepAgent", "EmotionAgent"}
RESEARCH_NOTICE = "Research-use analysis only; this output is not a medical diagnosis."


def _require_raw(state: SharedState):
    if state.raw_working is None:
        raise RuntimeError("EEGFileLoader must run before this tool")
    return state.raw_working


def _artifact_path(state: SharedState, stem: str, suffix: str = ".png") -> Path:
    count = sum(Path(item).stem.startswith(stem) for item in state.artifacts)
    return state.run_dir / f"{stem}_{count + 1}{suffix}"


def _matching_channels(raw: Any, requested: list[str]) -> list[str]:
    lookup = {normalize_channel(name): name for name in raw.ch_names}
    channel_types = dict(zip(raw.ch_names, raw.get_channel_types()))
    matched = []
    missing = []
    for name in requested:
        target = normalize_channel(name)
        actual = lookup.get(target)
        if not actual:
            candidates = [
                channel
                for key, channel in lookup.items()
                if key.startswith(target) or target in key
            ]
            eeg_candidates = [
                channel for channel in candidates if channel_types.get(channel) == "eeg"
            ]
            if len(eeg_candidates) == 1:
                actual = eeg_candidates[0]
            else:
                actual = candidates[0] if len(candidates) == 1 else None
        if actual:
            matched.append(actual)
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"Channels not present: {missing}")
    return matched


def _read_annotations(path: Path) -> mne.Annotations:
    if path.suffix.lower() != ".tsv":
        return mne.read_annotations(path)
    frame = pd.read_csv(path, sep="\t")
    required = {"onset", "duration"}
    if not required.issubset(frame.columns):
        raise ValueError(f"BIDS event file is missing columns: {sorted(required - set(frame.columns))}")
    description_column = next(
        (name for name in ("trial_type", "sleep_stage", "stage", "value") if name in frame.columns),
        None,
    )
    if description_column is None:
        raise ValueError("BIDS event file has no trial_type/sleep_stage/stage/value column")
    usable = frame.dropna(subset=["onset", "duration", description_column])
    return mne.Annotations(
        onset=usable["onset"].astype(float).tolist(),
        duration=usable["duration"].astype(float).tolist(),
        description=usable[description_column].astype(str).tolist(),
    )


def _apply_channel_types(raw: Any, path: Path) -> None:
    mapping: dict[str, str] = {}
    companion = path.with_name(path.stem.replace("_eeg", "_channels") + ".tsv")
    if companion.exists():
        frame = pd.read_csv(companion, sep="\t")
        if {"name", "type"}.issubset(frame.columns):
            aliases = {
                "EEG": "eeg",
                "EOG": "eog",
                "EMG": "emg",
                "ECG": "ecg",
                "EKG": "ecg",
                "RESP": "resp",
                "MISC": "misc",
            }
            for _, row in frame.iterrows():
                name = str(row["name"])
                channel_type = aliases.get(str(row["type"]).upper(), "misc")
                if name in raw.ch_names:
                    mapping[name] = channel_type
    # Some converted sleep datasets label every physical channel as EEG. Apply
    # high-confidence physiological name overrides after reading the sidecar.
    for name in raw.ch_names:
        normalized = normalize_channel(name)
        if (
            "eog" in normalized
            or normalized.startswith(("loc", "roc"))
            or normalized in {"e1m2", "e2m2"}
        ):
            mapping[name] = "eog"
        elif any(token in normalized for token in ("emg", "chin")):
            mapping[name] = "emg"
        elif any(token in normalized for token in ("ecg", "ekg")):
            mapping[name] = "ecg"
        elif (
            any(token in normalized for token in ("sao2", "spo2", "resp", "airflow"))
            or normalized.startswith(("dc", "x"))
        ):
            mapping[name] = "misc"
    if mapping:
        raw.set_channel_types(mapping, on_unit_change="ignore", verbose=False)


@registry.register(
    "EEGFileLoader",
    "Load an approved EDF, BDF, or FIF recording and optional sleep annotation into shared state.",
    ALL_AGENTS,
)
def eeg_file_loader(state: SharedState, file_path: str = "", label_path: str = "") -> dict[str, Any]:
    path = state.resolve_input_path(file_path, "eeg")
    if not path.exists():
        raise FileNotFoundError(path)
    extension = path.suffix.lower()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Channels contain different.*")
        warnings.filterwarnings("ignore", message="Highpass cutoff frequency.*")
        if extension == ".edf":
            raw = mne.io.read_raw_edf(path, preload=True, infer_types=True, verbose=False)
        elif extension == ".bdf":
            raw = mne.io.read_raw_bdf(path, preload=True, infer_types=True, verbose=False)
        elif extension == ".fif":
            raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        else:
            raise ValueError(f"Unsupported EEG format: {extension}")
    _apply_channel_types(raw, path)

    annotations = raw.annotations.copy() if len(raw.annotations) else None
    if state.annotation_path or label_path:
        annotation_path = state.resolve_input_path(label_path, "annotation")
        if not annotation_path.exists():
            raise FileNotFoundError(annotation_path)
        annotations = _read_annotations(annotation_path)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Limited .* annotation.*")
            raw.set_annotations(annotations)

    state.raw_original = raw.copy()
    state.raw_working = raw.copy()
    state.annotations = annotations
    state.sleep_stages = []
    state.features.clear()
    state.metadata = {
        "source": str(path),
        "format": extension.lstrip("."),
        "sampling_rate": float(raw.info["sfreq"]),
        "duration_seconds": float(raw.times[-1]) if raw.n_times else 0.0,
        "channels": list(raw.ch_names),
        "channel_types": dict(zip(raw.ch_names, raw.get_channel_types())),
        "eeg_channels": [
            raw.ch_names[index] for index in mne.pick_types(raw.info, eeg=True, exclude=[])
        ],
        "annotation_count": len(annotations) if annotations is not None else 0,
    }
    return {**state.metadata, "notice": RESEARCH_NOTICE}


@registry.register(
    "EEGPreprocessor",
    "Crop, filter, resample, re-reference, select channels, and optionally remove EOG artifacts with ICA.",
    ALL_AGENTS,
)
def eeg_preprocessor(
    state: SharedState,
    start_time: float | None = None,
    end_time: float | None = None,
    resampling_rate: int | None = None,
    bandpass_range: list[float] | None = None,
    notch_freq: float | None = None,
    reference: Literal["average"] | None = None,
    channels_to_include: list[str] | None = None,
    apply_ica: bool = False,
    ica_components: int | None = None,
) -> dict[str, Any]:
    raw = _require_raw(state).copy()
    operations: list[dict[str, Any]] = []
    if start_time is not None or end_time is not None:
        start = 0.0 if start_time is None else float(start_time)
        end = float(raw.times[-1]) if end_time is None else float(end_time)
        if start < 0 or end <= start or end > float(raw.times[-1]) + 1 / raw.info["sfreq"]:
            raise ValueError(f"Invalid crop range [{start}, {end}] for duration {raw.times[-1]:.3f}s")
        raw.crop(tmin=start, tmax=min(end, float(raw.times[-1])), include_tmax=False)
        operations.append({"crop_seconds": [start, end]})

    if channels_to_include:
        channels = _matching_channels(raw, channels_to_include)
        raw.pick(channels)
        operations.append({"channels_to_include": channels})

    if bandpass_range is not None:
        if len(bandpass_range) != 2:
            raise ValueError("bandpass_range must contain [low, high]")
        low, high = map(float, bandpass_range)
        if not 0 <= low < high < raw.info["sfreq"] / 2:
            raise ValueError("Bandpass frequencies must satisfy 0 <= low < high < Nyquist")
        raw.filter(low or None, high, verbose=False)
        operations.append({"bandpass_hz": [low, high]})

    if notch_freq is not None:
        notch = float(notch_freq)
        if not 0 < notch < raw.info["sfreq"] / 2:
            raise ValueError("notch_freq must be below Nyquist")
        raw.notch_filter([notch], verbose=False)
        operations.append({"notch_hz": notch})

    if resampling_rate is not None:
        if int(resampling_rate) <= 0:
            raise ValueError("resampling_rate must be positive")
        raw.resample(int(resampling_rate), npad="auto", verbose=False)
        operations.append({"resampling_rate": int(resampling_rate)})

    if reference:
        if reference.lower() != "average":
            raise ValueError("MVP supports reference='average' only")
        raw.set_eeg_reference("average", projection=False, verbose=False)
        operations.append({"reference": "average"})

    if apply_ica:
        eog_channels = [name for name in raw.ch_names if "eog" in name.lower()]
        if not eog_channels:
            raise ValueError("Automatic ICA artifact removal requires an EOG channel")
        picks = eeg_indices(raw)
        components = ica_components or min(15, len(picks))
        ica = mne.preprocessing.ICA(n_components=components, random_state=97, max_iter="auto")
        ica.fit(raw, picks=picks, verbose=False)
        bad, _ = ica.find_bads_eog(raw, ch_name=eog_channels[0], verbose=False)
        ica.apply(raw, exclude=bad, verbose=False)
        operations.append({"ica_components": components, "excluded_components": bad})

    state.raw_working = raw
    state.sleep_stages = []
    result = {
        "operations": operations,
        "sampling_rate": float(raw.info["sfreq"]),
        "duration_seconds": float(raw.times[-1]) if raw.n_times else 0.0,
        "channels": list(raw.ch_names),
        "notice": RESEARCH_NOTICE,
    }
    return result


@registry.register(
    "EEGSaver",
    "Save the current working EEG as a NumPy array artifact, optionally split into fixed-duration slices.",
    ALL_AGENTS,
)
def eeg_saver(
    state: SharedState,
    save_path_file: str = "processed_eeg.npy",
    slice_duration: float | None = None,
) -> dict[str, Any]:
    raw = _require_raw(state)
    requested = Path(save_path_file)
    if requested.is_absolute() or ".." in requested.parts:
        raise PermissionError("EEGSaver destinations must be simple filenames inside the run directory")
    filename = requested.name
    if not filename.lower().endswith(".npy"):
        filename += ".npy"
    output = state.run_dir / filename
    data = raw.get_data()
    shape: list[int]
    if slice_duration is not None:
        seconds = float(slice_duration)
        samples = int(round(seconds * float(raw.info["sfreq"])))
        if samples <= 0:
            raise ValueError("slice_duration must be positive")
        count = data.shape[1] // samples
        if count == 0:
            raise ValueError("slice_duration is longer than the recording")
        data = data[:, : count * samples].reshape(data.shape[0], count, samples).transpose(1, 0, 2)
    np.save(output, data.astype(np.float32, copy=False), allow_pickle=False)
    shape = list(data.shape)
    return {
        "artifact": state.add_artifact(output),
        "shape": shape,
        "dtype": "float32",
        "sampling_rate": float(raw.info["sfreq"]),
        "channels": list(raw.ch_names),
        "slice_duration": slice_duration,
    }


@registry.register(
    "EEGPloter",
    "Create a plot and save it as PNG. plot_type must be raw, average, psd, or connectivity.",
    ALL_AGENTS,
)
def eeg_ploter(
    state: SharedState,
    plot_type: Literal["raw", "average", "psd", "connectivity"] = "raw",
) -> dict[str, Any]:
    raw = _require_raw(state)
    mode = plot_type.lower().strip()
    if mode not in {"raw", "average", "psd", "connectivity"}:
        raise ValueError("plot_type must be raw, average, psd, or connectivity")
    data, names, sfreq, _ = eeg_data(raw, max_samples=state.config["tools"]["feature_max_samples"])
    path = _artifact_path(state, f"eeg_{mode}")
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    if mode == "raw":
        seconds = min(30.0, data.shape[1] / sfreq)
        end = max(1, int(seconds * sfreq))
        shown = data[: min(12, len(names)), :end] * 1e6
        scale = max(50.0, float(np.nanpercentile(np.abs(shown), 95)) * 2.5)
        times = np.arange(end) / sfreq
        for index, row in enumerate(shown):
            ax.plot(times, row + index * scale, linewidth=0.6)
        ax.set_yticks(np.arange(shown.shape[0]) * scale, names[: shown.shape[0]])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Channel / offset (µV)")
    elif mode == "average":
        average = np.mean(data, axis=0) * 1e6
        times = np.arange(len(average)) / sfreq
        ax.plot(times, average, linewidth=0.8)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Channel-average amplitude (µV)")
    elif mode == "psd":
        freqs, psd = welch_psd(data, sfreq)
        mask = (freqs >= 0.5) & (freqs <= min(45.0, sfreq / 2))
        for index in range(min(8, len(names))):
            ax.semilogy(freqs[mask], psd[index, mask], linewidth=0.9, label=names[index])
        ax.legend(fontsize=7, ncol=2)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (V²/Hz)")
    else:
        matrix = np.corrcoef(data[: min(20, len(names))])
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        labels = names[: matrix.shape[0]]
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        fig.colorbar(image, ax=ax, label="Pearson r")

    ax.set_title(f"EEG {mode}")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    artifact = state.add_artifact(path)
    return {"plot_type": mode, "artifact": artifact, "channels_plotted": min(len(names), 20)}


def _nonlinear_features(data: np.ndarray, names: list[str], nonlinear_type: str, max_samples: int):
    algorithms = {"apen", "sampen", "hfd", "lzc", "all"}
    requested = nonlinear_type.lower()
    if requested not in algorithms:
        raise ValueError(f"nonlinear_type must be one of {sorted(algorithms)}")
    output: dict[str, dict[str, float | None]] = {}
    for name, row in zip(names, data):
        if len(row) > max_samples:
            indices = np.linspace(0, len(row) - 1, max_samples, dtype=int)
            row = row[indices]
        record: dict[str, float | None] = {}
        if requested in {"apen", "all"}:
            record["approximate_entropy"] = approximate_entropy(row)
        if requested in {"sampen", "all"}:
            value = sample_entropy(row)
            record["sample_entropy"] = value if math.isfinite(value) else None
        if requested in {"hfd", "all"}:
            record["higuchi_fractal_dimension"] = higuchi_fd(row)
        if requested in {"lzc", "all"}:
            record["lempel_ziv_complexity"] = lempel_ziv_complexity(row)
        output[name] = record
    return output


@registry.register(
    "EEGFeatureAnalysis",
    "Extract per-channel EEG features. feature_type must be time_domain, freq_domain, nonlinear, connectivity, or all; nonlinear_type must be apen, sampen, hfd, lzc, or all.",
    ALL_AGENTS,
)
def eeg_feature_analysis(
    state: SharedState,
    feature_type: Literal[
        "time_domain", "freq_domain", "nonlinear", "connectivity", "all"
    ] = "all",
    nonlinear_type: Literal["apen", "sampen", "hfd", "lzc", "all"] = "all",
) -> dict[str, Any]:
    raw = _require_raw(state)
    kind = feature_type.lower().strip()
    if kind not in {"time_domain", "freq_domain", "nonlinear", "connectivity", "all"}:
        raise ValueError(
            "feature_type must be one of: time_domain, freq_domain, nonlinear, connectivity, all"
        )
    maximum = int(state.config["tools"]["feature_max_samples"])
    data, names, sfreq, sampled = eeg_data(raw, max_samples=maximum)
    result: dict[str, Any] = {
        "feature_type": kind,
        "channels": names,
        "sampling_rate": sfreq,
        "sampled_for_efficiency": sampled,
        "notice": RESEARCH_NOTICE,
    }
    if kind in {"time_domain", "all"}:
        result["time_domain"] = channel_records(names, time_features(data))
    if kind in {"freq_domain", "all"}:
        features = spectral_features(data, sfreq)
        flat: dict[str, np.ndarray] = {
            **{f"absolute_{key}": value for key, value in features["absolute"].items()},
            **{f"relative_{key}": value for key, value in features["relative"].items()},
            "spectral_entropy": features["spectral_entropy"],
            "peak_frequency_hz": features["peak_frequency_hz"],
            "sef95_hz": features["sef95_hz"],
            "theta_beta_ratio": features["theta_beta_ratio"],
            "theta_alpha_ratio": features["theta_alpha_ratio"],
            "alpha_beta_ratio": features["alpha_beta_ratio"],
        }
        result["freq_domain"] = channel_records(names, flat)
    if kind in {"nonlinear", "all"}:
        result["nonlinear"] = _nonlinear_features(
            data, names, nonlinear_type, int(state.config["tools"]["nonlinear_max_samples"])
        )
    if kind in {"connectivity", "all"}:
        limited = data[: min(16, len(names))]
        limited_names = names[: limited.shape[0]]
        corr = np.corrcoef(limited)
        analytic = sp_signal.hilbert(limited, axis=-1)
        phase = np.angle(analytic)
        plv = np.abs(np.mean(np.exp(1j * (phase[:, None, :] - phase[None, :, :])), axis=-1))
        coherence = np.eye(len(limited), dtype=float)
        for left in range(len(limited)):
            for right in range(left + 1, len(limited)):
                frequencies, values = sp_signal.coherence(
                    limited[left],
                    limited[right],
                    fs=sfreq,
                    nperseg=min(len(limited[left]), max(128, int(sfreq * 4))),
                )
                mask = (frequencies >= 0.5) & (frequencies <= min(45.0, sfreq / 2))
                score = float(np.mean(values[mask])) if np.any(mask) else float(np.mean(values))
                coherence[left, right] = coherence[right, left] = score
        result["connectivity"] = {
            "channels": limited_names,
            "pearson": corr.tolist(),
            "phase_locking_value": plv.tolist(),
            "magnitude_squared_coherence": coherence.tolist(),
        }
    state.features[kind] = sanitize(result)
    return result


@registry.register(
    "EEGQualityAssessor",
    "Detect flat, high-amplitude, statistical-outlier, and weakly-correlated EEG channels.",
    ALL_AGENTS,
)
def eeg_quality_assessor(
    state: SharedState,
    z_threshold: float = 3.0,
    corr_threshold: float = 0.4,
    amplitude_threshold: float = 100e-6,
) -> dict[str, Any]:
    raw = _require_raw(state)
    data, names, _, sampled = eeg_data(raw, max_samples=500_000)
    std = np.std(data, axis=-1)
    peak = np.ptp(data, axis=-1)
    log_std = np.log(std + 1e-20)
    robust_z = np.abs((log_std - np.median(log_std)) / (1.4826 * np.median(np.abs(log_std - np.median(log_std))) + 1e-20))
    if len(names) > 1:
        corr = np.corrcoef(data)
        mean_corr = (np.sum(np.abs(corr), axis=1) - 1) / (len(names) - 1)
    else:
        mean_corr = np.ones(1)
    reasons: dict[str, list[str]] = {}
    for index, name in enumerate(names):
        channel_reasons = []
        if std[index] < 1e-8:
            channel_reasons.append("flat_or_near_flat")
        if peak[index] > amplitude_threshold:
            channel_reasons.append("excessive_peak_to_peak")
        if robust_z[index] > z_threshold:
            channel_reasons.append("robust_variance_outlier")
        if mean_corr[index] < corr_threshold:
            channel_reasons.append("weak_interchannel_correlation")
        if channel_reasons:
            reasons[name] = channel_reasons
    score = 100.0 * (len(names) - len(reasons)) / max(1, len(names))
    threshold = float(state.config["tools"]["quality_pass_threshold"])
    return {
        "quality_score": round(score, 2),
        "pass": score >= threshold,
        "pass_threshold": threshold,
        "bad_channels": sorted(reasons),
        "reasons": reasons,
        "sampled_for_efficiency": sampled,
        "algorithm": "flatness + peak-to-peak + robust log-variance z-score + mean absolute correlation",
        "notice": RESEARCH_NOTICE,
    }


STAGE_MAP = {
    "W": "W",
    "WAKE": "W",
    "0": "W",
    "1": "N1",
    "N1": "N1",
    "2": "N2",
    "N2": "N2",
    "3": "N3",
    "N3": "N3",
    "4": "N3",
    "N4": "N3",
    "R": "R",
}
STAGE_NAMES = ["W", "N1", "N2", "N3", "R"]


def _stage_from_description(description: str) -> str | None:
    value = description.strip().upper().replace("SLEEP STAGE", "").strip()
    value = value.replace("REM", "R")
    return STAGE_MAP.get(value)


def _stages_from_annotations(state: SharedState) -> list[dict[str, Any]]:
    annotations = state.annotations
    if annotations is None or len(annotations) == 0:
        return []
    stages: list[dict[str, Any]] = []
    for onset, duration, description in zip(annotations.onset, annotations.duration, annotations.description):
        stage = _stage_from_description(str(description))
        if not stage:
            continue
        epochs = max(1, int(round(float(duration) / 30.0)))
        for index in range(epochs):
            start = float(onset) + index * 30.0
            stages.append(
                {
                    "epoch": len(stages),
                    "start": start,
                    "end": start + 30.0,
                    "stage": stage,
                    "source": "annotation",
                }
            )
    return stages


def _sleep_channel_indices(raw: Any) -> list[int]:
    lookup = {normalize_channel(name): index for index, name in enumerate(raw.ch_names)}
    selected = []
    for expected in ("fpzcz", "pzoz"):
        match = next((index for key, index in lookup.items() if expected in key), None)
        if match is None:
            raise ValueError("Sleep inference requires Fpz-Cz and Pz-Oz channels")
        selected.append(match)
    return selected


@registry.register(
    "SleepStager",
    "Return W/N1/N2/N3/REM epochs, preferring supplied annotations and otherwise using the bundled model.",
    {"SleepAgent"},
)
def sleep_stager(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    stages = _stages_from_annotations(state)
    source = "annotation"
    if not stages:
        source = "model"
        indices = _sleep_channel_indices(raw)
        data = raw.get_data(picks=indices)
        sfreq = float(raw.info["sfreq"])
        if sfreq != 100.0:
            data = sp_signal.resample(data, int(round(data.shape[1] * 100.0 / sfreq)), axis=-1)
            sfreq = 100.0
        epoch_samples = int(30 * sfreq)
        count = data.shape[1] // epoch_samples
        if count == 0:
            raise ValueError("At least 30 seconds are required for sleep staging")
        model = load_sleep_model(state.config["assets"]["sleep_checkpoint"])
        labels = []
        probabilities = []
        with torch.no_grad():
            for start in range(0, count, 64):
                batch = np.stack(
                    [data[:, i * epoch_samples : (i + 1) * epoch_samples] for i in range(start, min(start + 64, count))]
                )
                logits = model(torch.tensor(batch, dtype=torch.float32))
                prob = torch.softmax(logits, dim=1).cpu().numpy()
                probabilities.extend(prob.tolist())
                labels.extend(np.argmax(prob, axis=1).tolist())
        stages = [
            {
                "epoch": index,
                "start": index * 30.0,
                "end": (index + 1) * 30.0,
                "stage": STAGE_NAMES[label],
                "probabilities": {name: round(float(value), 5) for name, value in zip(STAGE_NAMES, probabilities[index])},
                "source": "model",
            }
            for index, label in enumerate(labels)
        ]
    state.sleep_stages = stages
    counts = {name: sum(item["stage"] == name for item in stages) for name in STAGE_NAMES}
    return {"source": source, "epoch_seconds": 30, "epoch_count": len(stages), "counts": counts}


@registry.register(
    "SleepHypnogramsPloter",
    "Plot the sleep-stage sequence as a hypnogram. Requires SleepStager.",
    {"SleepAgent"},
)
def sleep_hypnograms_ploter(state: SharedState) -> dict[str, Any]:
    if not state.sleep_stages:
        raise RuntimeError("SleepStager must run before SleepHypnogramsPloter")
    order = {"W": 0, "R": -1, "N1": -2, "N2": -3, "N3": -4}
    hours = np.array([item["start"] for item in state.sleep_stages]) / 3600.0
    values = np.array([order[item["stage"]] for item in state.sleep_stages])
    path = _artifact_path(state, "sleep_hypnogram")
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.step(hours, values, where="post", linewidth=0.9)
    ax.set_yticks(list(order.values()), list(order.keys()))
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Stage")
    ax.set_title("Sleep Hypnogram")
    ax.grid(alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"artifact": state.add_artifact(path), "epochs": len(values)}


def _preferred_picks(raw: Any, tokens: tuple[str, ...], limit: int = 2) -> list[int]:
    picks = eeg_indices(raw)
    preferred = [
        index
        for index in picks
        if any(token in normalize_channel(raw.ch_names[index]) for token in tokens)
    ]
    return (preferred or picks)[:limit]


def _stage_mask(state: SharedState, allowed: set[str], sample_count: int, sfreq: float) -> np.ndarray:
    mask = np.zeros(sample_count, dtype=bool)
    if not state.sleep_stages:
        mask[:] = True
        return mask
    for item in state.sleep_stages:
        if item["stage"] not in allowed:
            continue
        start = max(0, int(round(float(item["start"]) * sfreq)))
        end = min(sample_count, int(round(float(item["end"]) * sfreq)))
        mask[start:end] = True
    return mask


def _boolean_segments(mask: np.ndarray, sfreq: float) -> list[tuple[int, int, float]]:
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(start), int(end), float((end - start) / sfreq)) for start, end in zip(starts, ends)]


@registry.register(
    "SleepSpindleDetector",
    "Detect 11-16 Hz sleep spindles, prioritizing N2/N3 and reporting event density.",
    {"SleepAgent"},
)
def sleep_spindle_detector(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    sfreq = float(raw.info["sfreq"])
    low, high = map(float, state.config["tools"].get("spindle_band", [11.0, 16.0]))
    minimum, maximum = map(float, state.config["tools"].get("spindle_duration_seconds", [0.5, 2.0]))
    picks = _preferred_picks(raw, ("c3", "c4", "cz", "f3", "f4"), limit=3)
    allowed = _stage_mask(state, {"N2", "N3"}, raw.n_times, sfreq)
    eligible_minutes = float(np.sum(allowed) / sfreq / 60.0)
    sos = sp_signal.butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    smooth_samples = max(1, int(round(0.2 * sfreq)))
    kernel = np.ones(smooth_samples, dtype=float) / smooth_samples
    events: list[dict[str, Any]] = []
    for pick in picks:
        data = raw.get_data(picks=[pick])[0]
        filtered = sp_signal.sosfiltfilt(sos, data)
        envelope = np.convolve(np.abs(sp_signal.hilbert(filtered)), kernel, mode="same")
        baseline = envelope[allowed] if np.any(allowed) else envelope
        median = float(np.median(baseline))
        mad = float(np.median(np.abs(baseline - median)))
        threshold = median + 3.0 * 1.4826 * mad
        detection = (envelope >= threshold) & allowed
        for start, end, duration in _boolean_segments(detection, sfreq):
            if minimum <= duration <= maximum:
                events.append(
                    {
                        "channel": raw.ch_names[pick],
                        "start_seconds": start / sfreq,
                        "duration_seconds": duration,
                        "peak_envelope_uv": float(np.max(envelope[start:end]) * 1e6),
                        "threshold_uv": threshold * 1e6,
                    }
                )
    result = {
        "count": len(events),
        "eligible_n2_n3_minutes": eligible_minutes,
        "density_per_n2_n3_minute": len(events) / max(eligible_minutes, 1e-20),
        "channels": [raw.ch_names[index] for index in picks],
        "events": events[:1000],
        "algorithm": (
            f"{low:g}-{high:g} Hz Hilbert envelope, robust median + 3 MAD threshold, "
            f"{minimum:g}-{maximum:g} s duration, N2/N3 when staging is available"
        ),
        "notice": RESEARCH_NOTICE,
    }
    state.results["sleep_spindles"] = sanitize(result)
    return result


@registry.register(
    "SleepKComplexDetector",
    "Detect high-amplitude biphasic K-complex candidates, primarily during N2 sleep.",
    {"SleepAgent"},
)
def sleep_k_complex_detector(state: SharedState, plot_k_complex: bool = False) -> dict[str, Any]:
    raw = _require_raw(state)
    sfreq = float(raw.info["sfreq"])
    picks = _preferred_picks(raw, ("c3", "c4", "cz", "f3", "f4"), limit=3)
    allowed = _stage_mask(state, {"N2"}, raw.n_times, sfreq)
    low, high = map(float, state.config["tools"].get("k_complex_band", [0.3, 4.0]))
    negative_threshold = float(
        state.config["tools"].get("k_complex_negative_threshold_uv", 75.0)
    ) * 1e-6
    peak_to_peak_threshold = float(
        state.config["tools"].get("k_complex_peak_to_peak_uv", 100.0)
    ) * 1e-6
    sos = sp_signal.butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    events: list[dict[str, Any]] = []
    examples: list[tuple[str, np.ndarray, float]] = []
    for pick in picks:
        filtered = sp_signal.sosfiltfilt(sos, raw.get_data(picks=[pick])[0])
        troughs, properties = sp_signal.find_peaks(
            -filtered,
            height=negative_threshold,
            distance=max(1, int(0.8 * sfreq)),
        )
        for trough, negative_height in zip(troughs, properties["peak_heights"]):
            if not allowed[trough]:
                continue
            right = min(len(filtered), trough + int(1.5 * sfreq))
            if right <= trough + 1:
                continue
            positive_offset = int(np.argmax(filtered[trough:right]))
            positive = trough + positive_offset
            peak_to_peak = float(filtered[positive] - filtered[trough])
            delay = (positive - trough) / sfreq
            if peak_to_peak < peak_to_peak_threshold or not 0.1 <= delay <= 1.5:
                continue
            events.append(
                {
                    "channel": raw.ch_names[pick],
                    "time_seconds": trough / sfreq,
                    "negative_peak_uv": -float(negative_height) * 1e6,
                    "peak_to_peak_uv": peak_to_peak * 1e6,
                    "rebound_delay_seconds": delay,
                }
            )
            if plot_k_complex and len(examples) < 6:
                start = max(0, trough - int(sfreq))
                end = min(len(filtered), trough + int(2 * sfreq))
                examples.append((raw.ch_names[pick], filtered[start:end] * 1e6, (trough - start) / sfreq))
    artifact = None
    if plot_k_complex:
        path = _artifact_path(state, "sleep_k_complex")
        fig, axes = plt.subplots(max(1, len(examples)), 1, figsize=(9, 2.2 * max(1, len(examples))), squeeze=False)
        if not examples:
            axes[0, 0].text(0.5, 0.5, "No K-complex candidates detected", ha="center", va="center")
            axes[0, 0].set_axis_off()
        for axis, (channel, waveform, event_time) in zip(axes[:, 0], examples):
            times = np.arange(len(waveform)) / sfreq - event_time
            axis.plot(times, waveform, linewidth=0.8)
            axis.axvline(0, color="red", linestyle="--", linewidth=0.7)
            axis.set_title(channel)
            axis.set_ylabel("µV")
        axes[-1, 0].set_xlabel("Time from negative peak (s)")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        artifact = state.add_artifact(path)
    n2_minutes = float(np.sum(allowed) / sfreq / 60.0)
    result = {
        "count": len(events),
        "n2_minutes": n2_minutes,
        "density_per_n2_minute": len(events) / max(n2_minutes, 1e-20),
        "channels": [raw.ch_names[index] for index in picks],
        "events": events[:1000],
        "artifact": artifact,
        "algorithm": (
            f"N2-preferred {low:g}-{high:g} Hz biphasic wave; negative peak >= "
            f"{negative_threshold * 1e6:.0f} µV and peak-to-peak >= "
            f"{peak_to_peak_threshold * 1e6:.0f} µV"
        ),
        "notice": RESEARCH_NOTICE,
    }
    state.results["sleep_k_complexes"] = sanitize(result)
    return result


@registry.register(
    "SleepSlowWaveDetector",
    "Detect 0.5-2 Hz N3 slow waves with at least 75 µV peak-to-peak amplitude.",
    {"SleepAgent"},
)
def sleep_slow_wave_detector(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    if not state.sleep_stages:
        raise RuntimeError("SleepStager must run before SleepSlowWaveDetector")
    picks = eeg_indices(raw)
    eligible = [i for i in picks if any(token in raw.ch_names[i].lower() for token in ("fp", "fz", "cz", "f3", "f4", "c3", "c4"))]
    picks = eligible or picks[:2]
    sfreq = float(raw.info["sfreq"])
    low, high = map(float, state.config["tools"]["slow_wave_band"])
    sos = sp_signal.butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    threshold = float(state.config["tools"]["slow_wave_min_peak_to_peak_uv"]) * 1e-6
    events: list[dict[str, Any]] = []
    n3_seconds = 0.0
    for epoch in state.sleep_stages:
        if epoch["stage"] != "N3":
            continue
        start, end = float(epoch["start"]), float(epoch["end"])
        if end > raw.times[-1] + 1 / sfreq:
            continue
        n3_seconds += end - start
        start_sample, end_sample = int(start * sfreq), int(end * sfreq)
        for pick in picks:
            segment = raw.get_data(picks=[pick], start=start_sample, stop=end_sample)[0]
            if len(segment) < sfreq * 2:
                continue
            filtered = sp_signal.sosfiltfilt(sos, segment)
            troughs, _ = sp_signal.find_peaks(-filtered, distance=max(1, int(0.5 * sfreq)))
            for trough in troughs:
                right_end = min(len(filtered), trough + int(1.0 * sfreq))
                if right_end <= trough + 1:
                    continue
                positive_offset = int(np.argmax(filtered[trough:right_end]))
                peak = trough + positive_offset
                amplitude = filtered[peak] - filtered[trough]
                if amplitude >= threshold:
                    events.append(
                        {
                            "channel": raw.ch_names[pick],
                            "time_seconds": start + trough / sfreq,
                            "peak_to_peak_uv": amplitude * 1e6,
                        }
                    )
    density = len(events) / max(n3_seconds / 60.0, 1e-20)
    result = {
        "count": len(events),
        "n3_minutes": n3_seconds / 60.0,
        "density_per_n3_minute": density,
        "events": events[:1000],
        "algorithm": f"N3-only {low}-{high} Hz, trough-to-next-positive peak >= {threshold * 1e6:.1f} µV",
        "notice": RESEARCH_NOTICE,
    }
    state.results["slow_waves"] = sanitize(result)
    return result


@registry.register(
    "SleepArousalDetector",
    "Detect 3-15 second cortical arousal candidates from abrupt 8-30 Hz power increases during sleep.",
    {"SleepAgent"},
)
def sleep_arousal_detector(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    if not state.sleep_stages:
        raise RuntimeError("SleepStager must run before SleepArousalDetector")
    sfreq = float(raw.info["sfreq"])
    picks = _preferred_picks(raw, ("c3", "c4", "cz", "f3", "f4"), limit=3)
    low, high = map(float, state.config["tools"].get("arousal_band", [8.0, 30.0]))
    sos = sp_signal.butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    window_samples = max(1, int(round(sfreq)))
    full_windows = raw.n_times // window_samples
    if full_windows < 3:
        raise ValueError("At least three seconds are required for arousal detection")
    powers = []
    for pick in picks:
        data = raw.get_data(picks=[pick], stop=full_windows * window_samples)[0]
        filtered = sp_signal.sosfiltfilt(sos, data)
        powers.append(np.mean(filtered.reshape(full_windows, window_samples) ** 2, axis=1))
    power = np.median(np.stack(powers), axis=0)
    allowed_samples = _stage_mask(
        state, {"N1", "N2", "N3", "R"}, full_windows * window_samples, sfreq
    )
    allowed = allowed_samples.reshape(full_windows, window_samples).any(axis=1)
    baseline = power[allowed] if np.any(allowed) else power
    median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - median)))
    threshold = median + 3.0 * 1.4826 * mad
    candidates = (power >= threshold) & allowed
    events = []
    for start, end, duration in _boolean_segments(candidates, 1.0):
        if 3.0 <= duration <= 15.0:
            events.append(
                {
                    "start_seconds": float(start),
                    "duration_seconds": duration,
                    "peak_power_ratio": float(np.max(power[start:end]) / max(median, 1e-30)),
                }
            )
    sleep_minutes = float(np.sum(allowed) / 60.0)
    result = {
        "count": len(events),
        "sleep_minutes": sleep_minutes,
        "index_per_sleep_hour": len(events) / max(sleep_minutes / 60.0, 1e-20),
        "channels": [raw.ch_names[index] for index in picks],
        "events": events[:1000],
        "algorithm": (
            f"1 s median {low:g}-{high:g} Hz power, robust median + 3 MAD threshold, "
            "contiguous duration 3-15 s during scored sleep"
        ),
        "notice": RESEARCH_NOTICE,
    }
    state.results["sleep_arousals"] = sanitize(result)
    return result


@registry.register(
    "SleepSpectrogramPloter",
    "Create a whole-night 0.5-30 Hz hypnospectrogram artifact from a representative EEG channel.",
    {"SleepAgent"},
)
def sleep_spectrogram_ploter(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    sfreq = float(raw.info["sfreq"])
    pick = _preferred_picks(raw, ("c3", "c4", "cz", "f3", "f4"), limit=1)[0]
    data = raw.get_data(picks=[pick])[0]
    segment = min(len(data), max(128, int(round(30.0 * sfreq))))
    overlap = min(segment - 1, int(round(15.0 * sfreq)))
    frequencies, times, spectrum = sp_signal.spectrogram(
        data,
        fs=sfreq,
        window="hann",
        nperseg=segment,
        noverlap=overlap,
        scaling="density",
        mode="psd",
    )
    mask = (frequencies >= 0.5) & (frequencies <= min(30.0, sfreq / 2))
    shown = 10.0 * np.log10(spectrum[mask] + 1e-30)
    lower, upper = np.nanpercentile(shown, [5, 95])
    path = _artifact_path(state, "sleep_spectrogram")
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    image = ax.pcolormesh(
        times / 3600.0,
        frequencies[mask],
        shown,
        shading="auto",
        cmap="magma",
        vmin=lower,
        vmax=upper,
    )
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Whole-night hypnospectrogram: {raw.ch_names[pick]}")
    fig.colorbar(image, ax=ax, label="PSD (dB V²/Hz)")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {
        "artifact": state.add_artifact(path),
        "channel": raw.ch_names[pick],
        "frequency_range_hz": [0.5, min(30.0, sfreq / 2)],
        "time_bins": len(times),
        "frequency_bins": int(np.sum(mask)),
    }


def _sleep_duration_summary(stages: list[dict[str, Any]]) -> dict[str, float]:
    durations = {name: 0.0 for name in STAGE_NAMES}
    for item in stages:
        durations[item["stage"]] += float(item["end"] - item["start"])
    total = sum(durations.values())
    sleep = total - durations["W"]
    first_sleep = next((index for index, item in enumerate(stages) if item["stage"] != "W"), None)
    last_sleep = next(
        (index for index in range(len(stages) - 1, -1, -1) if stages[index]["stage"] != "W"),
        None,
    )
    onset = 0.0 if first_sleep is None else stages[first_sleep]["start"] - stages[0]["start"]
    waso = 0.0
    if first_sleep is not None and last_sleep is not None:
        waso = sum(
            item["end"] - item["start"]
            for item in stages[first_sleep : last_sleep + 1]
            if item["stage"] == "W"
        )
    rem_onset = next(
        (
            item["start"] - stages[0]["start"]
            for item in stages
            if item["stage"] == "R"
        ),
        float("nan"),
    )
    return {
        "recording_seconds": total,
        "sleep_seconds": sleep,
        "sleep_efficiency_percent": 100.0 * sleep / max(total, 1e-20),
        "sleep_onset_minutes": onset / 60.0,
        "waso_minutes": waso / 60.0,
        "n3_percent_of_sleep": 100.0 * durations["N3"] / max(sleep, 1e-20),
        "rem_onset_minutes": rem_onset / 60.0,
    }


@registry.register(
    "SleepDisorderRiskAssessor",
    "Synthesize research-only sleep risk flags; requires SleepStager plus spindle, K-complex, and arousal detector results.",
    {"SleepAgent"},
)
def sleep_disorder_risk_assessor(state: SharedState) -> dict[str, Any]:
    if not state.sleep_stages:
        raise RuntimeError("SleepStager must run before SleepDisorderRiskAssessor")
    required = ["SleepSpindleDetector", "SleepKComplexDetector", "SleepArousalDetector"]
    missing = [name for name in required if name not in state.results]
    if missing:
        raise RuntimeError(f"SleepDisorderRiskAssessor requires precursor results: {missing}")
    metrics = _sleep_duration_summary(state.sleep_stages)
    spindles = state.results["SleepSpindleDetector"]
    k_complexes = state.results["SleepKComplexDetector"]
    arousals = state.results["SleepArousalDetector"]
    insomnia_points = int(metrics["sleep_onset_minutes"] > 30) + int(metrics["waso_minutes"] > 30)
    insomnia_points += int(metrics["sleep_efficiency_percent"] < 85)
    apnea_points = int(float(arousals["index_per_sleep_hour"]) >= 10)
    narcolepsy_points = int(
        math.isfinite(metrics["rem_onset_minutes"]) and metrics["rem_onset_minutes"] < 15
    )
    deep_deficit_points = int(metrics["n3_percent_of_sleep"] < 10)
    neuro_points = int(float(spindles["density_per_n2_n3_minute"]) < 0.5)
    neuro_points += int(float(k_complexes["density_per_n2_minute"]) < 0.1)

    def category(points: int, high_at: int = 2) -> str:
        return "High" if points >= high_at else "Moderate" if points == 1 else "Low"

    result = {
        "risks": {
            "insomnia": category(insomnia_points),
            "apnea_eeg_proxy": category(apnea_points, high_at=2),
            "narcolepsy_proxy": category(narcolepsy_points, high_at=2),
            "deep_sleep_deficit": category(deep_deficit_points, high_at=2),
            "neurodegeneration_proxy": category(neuro_points),
        },
        "evidence": {
            **metrics,
            "spindle_density_per_n2_n3_minute": spindles["density_per_n2_n3_minute"],
            "k_complex_density_per_n2_minute": k_complexes["density_per_n2_minute"],
            "arousal_index_per_sleep_hour": arousals["index_per_sleep_hour"],
        },
        "rules": {
            "insomnia": "SOL >30 min, WASO >30 min, or SE <85%",
            "apnea_eeg_proxy": "arousal index >=10/h; airflow and SpO2 are required for apnea diagnosis",
            "narcolepsy_proxy": "REM onset <15 min; clinical MSLT is required",
            "deep_sleep_deficit": "N3 <10% of total sleep time",
            "neurodegeneration_proxy": "low spindle and/or K-complex density; non-specific EEG proxy",
        },
        "notice": RESEARCH_NOTICE,
    }
    state.results["sleep_disorder_risk"] = sanitize(result)
    return result


@registry.register(
    "SleepReportGenerator",
    "Compute TST, sleep efficiency, sleep onset latency, WASO, and stage distribution.",
    {"SleepAgent"},
)
def sleep_report_generator(state: SharedState) -> dict[str, Any]:
    if not state.sleep_stages:
        raise RuntimeError("SleepStager must run before SleepReportGenerator")
    stages = state.sleep_stages
    durations = {name: 0.0 for name in STAGE_NAMES}
    for item in stages:
        durations[item["stage"]] += float(item["end"] - item["start"])
    total = sum(durations.values())
    sleep = total - durations["W"]
    first_sleep = next((index for index, item in enumerate(stages) if item["stage"] != "W"), None)
    last_sleep = next((index for index in range(len(stages) - 1, -1, -1) if stages[index]["stage"] != "W"), None)
    sol = 0.0 if first_sleep is None else stages[first_sleep]["start"] - stages[0]["start"]
    waso = 0.0
    if first_sleep is not None and last_sleep is not None:
        waso = sum(
            item["end"] - item["start"]
            for item in stages[first_sleep : last_sleep + 1]
            if item["stage"] == "W"
        )
    report = {
        "recording_minutes": total / 60.0,
        "total_sleep_time_minutes": sleep / 60.0,
        "sleep_efficiency_percent": 100.0 * sleep / max(total, 1e-20),
        "sleep_onset_latency_minutes": sol / 60.0,
        "wake_after_sleep_onset_minutes": waso / 60.0,
        "stage_minutes": {key: value / 60.0 for key, value in durations.items()},
        "stage_percent_of_sleep": {
            key: (100.0 * value / max(sleep, 1e-20) if key != "W" else None)
            for key, value in durations.items()
        },
        "slow_wave_summary": state.results.get("slow_waves"),
        "notice": RESEARCH_NOTICE,
    }
    state.results["sleep_report"] = sanitize(report)
    return report


def _window_ratios(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    picks = eeg_indices(raw)
    preferred = [i for i in picks if any(token in raw.ch_names[i].lower() for token in ("fp", "fz", "cz", "f3", "f4", "c3", "c4"))]
    proxy = not bool(preferred)
    picks = preferred or picks
    sfreq = float(raw.info["sfreq"])
    window_seconds = int(state.config["tools"]["workload_window_seconds"])
    window_samples = int(window_seconds * sfreq)
    count = raw.n_times // window_samples
    if count == 0:
        raise ValueError(f"At least {window_seconds} seconds are required")
    maximum = int(state.config["tools"]["workload_max_windows"])
    selected = np.linspace(0, count - 1, min(count, maximum), dtype=int)
    theta_alpha, theta_beta, alpha, beta = [], [], [], []
    for index in selected:
        data = raw.get_data(picks=picks, start=index * window_samples, stop=(index + 1) * window_samples)
        features = spectral_features(data, sfreq)
        theta_alpha.append(float(np.median(features["theta_alpha_ratio"])))
        theta_beta.append(float(np.median(features["theta_beta_ratio"])))
        alpha.append(float(np.median(features["absolute"]["alpha"])))
        beta.append(float(np.median(features["absolute"]["beta"])))
    return {
        "theta_alpha": np.asarray(theta_alpha),
        "theta_beta": np.asarray(theta_beta),
        "alpha": np.asarray(alpha),
        "beta": np.asarray(beta),
        "channels": [raw.ch_names[i] for i in picks],
        "proxy_channels": proxy,
        "window_seconds": window_seconds,
    }


def _trend(values: np.ndarray) -> tuple[float, str]:
    span = max(1, int(math.ceil(len(values) * 0.2)))
    first = float(np.median(values[:span]))
    last = float(np.median(values[-span:]))
    change = (last - first) / (abs(first) + 1e-20)
    return change, "elevated" if change >= 0.2 else "decreased" if change <= -0.2 else "stable"


def _resolve_named_channel(raw: Any, requested: str) -> str:
    target = normalize_channel(requested)
    exact = [name for name in raw.ch_names if normalize_channel(name) == target]
    if exact:
        return exact[0]
    partial = [
        name
        for name in raw.ch_names
        if normalize_channel(name).startswith(target) or target in normalize_channel(name)
    ]
    channel_types = dict(zip(raw.ch_names, raw.get_channel_types()))
    eeg_partial = [name for name in partial if channel_types.get(name) == "eeg"]
    if len(eeg_partial) == 1:
        return eeg_partial[0]
    if len(partial) == 1:
        return partial[0]
    raise ValueError(f"Unable to resolve a unique EEG channel for {requested!r}: {partial}")


@registry.register(
    "EmotionFAAAnalyzer",
    "Calculate frontal alpha asymmetry from specified left and right frontal EEG channels.",
    {"EmotionAgent"},
)
def emotion_faa_analyzer(state: SharedState, left_ch: str, right_ch: str) -> dict[str, Any]:
    raw = _require_raw(state)
    left = _resolve_named_channel(raw, left_ch)
    right = _resolve_named_channel(raw, right_ch)
    data = raw.get_data(picks=[left, right])
    sfreq = float(raw.info["sfreq"])
    features = spectral_features(data, sfreq)
    left_alpha, right_alpha = map(float, features["absolute"]["alpha"])
    faa = math.log(right_alpha + 1e-30) - math.log(left_alpha + 1e-30)
    threshold = float(state.config["tools"].get("faa_neutral_threshold", 0.05))
    if faa > threshold:
        interpretation = "left-dominant cortical activation / approach-valence proxy"
    elif faa < -threshold:
        interpretation = "right-dominant cortical activation / withdrawal-valence proxy"
    else:
        interpretation = "approximately symmetric frontal alpha activity"
    result = {
        "left_channel": left,
        "right_channel": right,
        "left_alpha_power": left_alpha,
        "right_alpha_power": right_alpha,
        "frontal_alpha_asymmetry": faa,
        "neutral_threshold": threshold,
        "interpretation": interpretation,
        "algorithm": "FAA = ln(right alpha power) - ln(left alpha power), alpha=8-13 Hz",
        "notice": RESEARCH_NOTICE,
    }
    state.results["emotion_faa"] = sanitize(result)
    return result


@registry.register(
    "EmotionBiomarkerExtractor",
    "Extract BAR, TBR, TAR, and alpha peak frequency biomarkers from EEG channels.",
    {"EmotionAgent"},
)
def emotion_biomarker_extractor(state: SharedState) -> dict[str, Any]:
    raw = _require_raw(state)
    data, names, sfreq, sampled = eeg_data(
        raw, max_samples=int(state.config["tools"]["feature_max_samples"])
    )
    features = spectral_features(data, sfreq)
    alpha = features["absolute"]["alpha"]
    beta = features["absolute"]["beta"]
    theta = features["absolute"]["theta"]
    bar_by_channel = beta / (alpha + 1e-30)
    tbr_by_channel = theta / (beta + 1e-30)
    tar_by_channel = theta / (alpha + 1e-30)
    frequencies, psd = welch_psd(data, sfreq)
    alpha_mask = (frequencies >= BANDS["alpha"][0]) & (frequencies < BANDS["alpha"][1])
    if not np.any(alpha_mask):
        raise ValueError("Sampling rate does not support alpha peak frequency estimation")
    alpha_frequencies = frequencies[alpha_mask]
    apf = alpha_frequencies[np.argmax(psd[:, alpha_mask], axis=1)]
    bar = float(np.median(bar_by_channel))
    tbr = float(np.median(tbr_by_channel))
    tar = float(np.median(tar_by_channel))
    peak = float(np.median(apf))
    result = {
        "beta_alpha_ratio": bar,
        "theta_beta_ratio": tbr,
        "theta_alpha_ratio": tar,
        "alpha_peak_frequency_hz": peak,
        "per_channel": {
            name: {
                "beta_alpha_ratio": float(bar_by_channel[index]),
                "theta_beta_ratio": float(tbr_by_channel[index]),
                "theta_alpha_ratio": float(tar_by_channel[index]),
                "alpha_peak_frequency_hz": float(apf[index]),
            }
            for index, name in enumerate(names)
        },
        "interpretation": {
            "stress_arousal": "elevated proxy" if bar >= 1.0 else "not elevated by BAR proxy",
            "attention_control": "reduced proxy" if tbr >= 2.0 else "not reduced by TBR proxy",
            "drowsiness_fatigue": "elevated proxy" if tar >= 2.0 else "not elevated by TAR proxy",
            "processing_speed": "lower alpha-peak proxy" if peak < 9.0 else "typical alpha-peak proxy",
        },
        "thresholds": {"BAR": 1.0, "TBR": 2.0, "TAR": 2.0, "APF_hz": 9.0},
        "sampled_for_efficiency": sampled,
        "algorithm": "median whole-recording Welch band-power ratios and per-channel 8-13 Hz peak",
        "notice": RESEARCH_NOTICE,
    }
    state.results["emotion_biomarkers"] = sanitize(result)
    return result


@registry.register(
    "MentalWorkloadCalculator",
    "Estimate fatigue and workload from windowed Theta/Alpha and Theta/Beta ratios and their trends.",
    {"EmotionAgent"},
)
def mental_workload_calculator(state: SharedState) -> dict[str, Any]:
    values = _window_ratios(state)
    tar_change, fatigue = _trend(values["theta_alpha"])
    tbr_change, workload = _trend(values["theta_beta"])
    result = {
        "theta_alpha_ratio_median": float(np.median(values["theta_alpha"])),
        "theta_beta_ratio_median": float(np.median(values["theta_beta"])),
        "theta_alpha_first_to_last_change": tar_change,
        "theta_beta_first_to_last_change": tbr_change,
        "fatigue_trend": fatigue,
        "workload_trend": workload,
        "trend_threshold": 0.20,
        "window_seconds": values["window_seconds"],
        "channels": values["channels"],
        "proxy_channel_warning": (
            "Preferred frontal/central channels were unavailable; all EEG channels were used as proxies."
            if values["proxy_channels"]
            else None
        ),
        "notice": RESEARCH_NOTICE,
    }
    state.results["mental_workload"] = sanitize(result)
    return result


@registry.register(
    "EmotionStabilityAnalyzer",
    "Estimate emotional stability using windowed Alpha/Beta variability and signal sample entropy.",
    {"EmotionAgent"},
)
def emotion_stability_analyzer(state: SharedState) -> dict[str, Any]:
    values = _window_ratios(state)
    alpha_cv = float(np.std(values["alpha"]) / (abs(np.mean(values["alpha"])) + 1e-20))
    beta_cv = float(np.std(values["beta"]) / (abs(np.mean(values["beta"])) + 1e-20))
    variability = (alpha_cv + beta_cv) / 2.0
    score = 100.0 / (1.0 + variability)
    stable = float(state.config["tools"]["stability_stable_threshold"])
    variable = float(state.config["tools"]["stability_variable_threshold"])
    category = "stable" if score >= stable else "variable" if score >= variable else "highly_variable"
    raw = _require_raw(state)
    data, _, _, _ = eeg_data(raw, max_samples=int(state.config["tools"]["nonlinear_max_samples"]))
    entropy = sample_entropy(data[0])
    result = {
        "alpha_power_cv": alpha_cv,
        "beta_power_cv": beta_cv,
        "mean_bandpower_variability": variability,
        "sample_entropy": entropy if math.isfinite(entropy) else None,
        "stability_score": score,
        "category": category,
        "category_thresholds": {"stable": stable, "variable": variable},
        "channels": values["channels"],
        "proxy_channel_warning": (
            "Preferred frontal/central channels were unavailable; all EEG channels were used as proxies."
            if values["proxy_channels"]
            else None
        ),
        "algorithm": "score = 100 / (1 + mean(CV(alpha power), CV(beta power)))",
        "notice": RESEARCH_NOTICE,
    }
    state.results["emotion_stability"] = sanitize(result)
    return result


@registry.register(
    "MentalHealthRiskAssessor",
    "Synthesize Low/Moderate/High depression, anxiety, and burnout proxies; requires at least two emotion/workload precursor tools.",
    {"EmotionAgent"},
)
def mental_health_risk_assessor(state: SharedState) -> dict[str, Any]:
    precursor_names = [
        "EmotionFAAAnalyzer",
        "EmotionBiomarkerExtractor",
        "EmotionStabilityAnalyzer",
        "MentalWorkloadCalculator",
    ]
    available = [name for name in precursor_names if name in state.results]
    if len(available) < 2:
        raise RuntimeError(
            "MentalHealthRiskAssessor requires at least two precursor emotion/workload tools"
        )
    faa = state.results.get("EmotionFAAAnalyzer", {})
    biomarkers = state.results.get("EmotionBiomarkerExtractor", {})
    stability = state.results.get("EmotionStabilityAnalyzer", {})
    workload = state.results.get("MentalWorkloadCalculator", {})
    depression_points = 0
    anxiety_points = 0
    burnout_points = 0
    if faa:
        depression_points += int(float(faa["frontal_alpha_asymmetry"]) < -0.05)
    if biomarkers:
        depression_points += int(float(biomarkers["alpha_peak_frequency_hz"]) < 9.0)
        anxiety_points += int(float(biomarkers["beta_alpha_ratio"]) >= 1.0)
        burnout_points += int(float(biomarkers["theta_alpha_ratio"]) >= 2.0)
    if stability:
        category_value = str(stability["category"])
        anxiety_points += int(category_value != "stable")
        burnout_points += int(category_value == "highly_variable")
        depression_points += int(category_value == "highly_variable")
    if workload:
        anxiety_points += int(str(workload["workload_trend"]) == "elevated")
        burnout_points += int(str(workload["fatigue_trend"]) == "elevated")
        burnout_points += int(str(workload["workload_trend"]) == "elevated")

    def risk(points: int) -> str:
        return "High" if points >= 3 else "Moderate" if points >= 1 else "Low"

    result = {
        "risks": {
            "depression": risk(depression_points),
            "anxiety": risk(anxiety_points),
            "burnout": risk(burnout_points),
        },
        "point_scores": {
            "depression": depression_points,
            "anxiety": anxiety_points,
            "burnout": burnout_points,
        },
        "precursor_tools": available,
        "rules": {
            "depression": "withdrawal FAA, APF <9 Hz, and/or highly variable stability proxy",
            "anxiety": "BAR >=1, unstable regulation, and/or elevated workload trend",
            "burnout": "TAR >=2, fatigue/workload accumulation, and/or highly variable stability",
            "categories": "Low=0 points, Moderate=1-2, High>=3",
        },
        "notice": RESEARCH_NOTICE,
    }
    state.results["mental_health_risk"] = sanitize(result)
    return result
