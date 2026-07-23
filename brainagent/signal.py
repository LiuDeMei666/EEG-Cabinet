from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy import signal, stats


BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def normalize_channel(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("eeg", ""))


def eeg_indices(raw: Any) -> list[int]:
    import mne

    picks = list(mne.pick_types(raw.info, eeg=True, exclude=[]))
    if picks:
        return picks
    excluded = ("eog", "emg", "ecg", "resp", "temp", "event", "marker")
    guessed = [i for i, name in enumerate(raw.ch_names) if not any(x in name.lower() for x in excluded)]
    if not guessed:
        raise ValueError("No EEG channels could be identified")
    return guessed


def eeg_data(raw: Any, max_samples: int | None = None) -> tuple[np.ndarray, list[str], float, bool]:
    picks = eeg_indices(raw)
    data = raw.get_data(picks=picks)
    sampled = False
    if max_samples and data.shape[1] > max_samples:
        # Keep the original sampling interval. Uniform index decimation without
        # an anti-aliasing filter corrupts EEG band powers while still claiming
        # the original sampling rate.
        start = (data.shape[1] - max_samples) // 2
        data = data[:, start : start + max_samples]
        sampled = True
    return data, [raw.ch_names[i] for i in picks], float(raw.info["sfreq"]), sampled


def welch_psd(data: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    nperseg = max(32, min(data.shape[-1], int(sfreq * 4)))
    freqs, psd = signal.welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    return freqs, psd


def integrate_band(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> np.ndarray:
    mask = (freqs >= low) & (freqs < high)
    if mask.sum() < 2:
        return np.zeros(psd.shape[:-1], dtype=float)
    return np.trapz(psd[..., mask], freqs[mask], axis=-1)


def spectral_features(data: np.ndarray, sfreq: float) -> dict[str, Any]:
    freqs, psd = welch_psd(data, sfreq)
    upper = min(45.0, sfreq / 2.0)
    total = integrate_band(freqs, psd, 0.5, upper) + 1e-20
    absolute: dict[str, np.ndarray] = {}
    relative: dict[str, np.ndarray] = {}
    for name, (low, high) in BANDS.items():
        if low >= sfreq / 2.0:
            values = np.zeros(data.shape[0])
        else:
            values = integrate_band(freqs, psd, low, min(high, sfreq / 2.0))
        absolute[name] = values
        relative[name] = values / total

    normalized = psd / (psd.sum(axis=-1, keepdims=True) + 1e-20)
    spectral_entropy = -np.sum(normalized * np.log2(normalized + 1e-20), axis=-1)
    spectral_entropy /= np.log2(max(2, normalized.shape[-1]))
    peak_frequency = freqs[np.argmax(psd, axis=-1)]
    cumulative = np.cumsum(psd, axis=-1)
    target = cumulative[:, -1:] * 0.95
    sef95 = np.array([freqs[min(np.searchsorted(row, tgt), len(freqs) - 1)] for row, tgt in zip(cumulative, target[:, 0])])
    return {
        "absolute": absolute,
        "relative": relative,
        "spectral_entropy": spectral_entropy,
        "peak_frequency_hz": peak_frequency,
        "sef95_hz": sef95,
        "theta_beta_ratio": absolute["theta"] / (absolute["beta"] + 1e-20),
        "theta_alpha_ratio": absolute["theta"] / (absolute["alpha"] + 1e-20),
        "alpha_beta_ratio": absolute["alpha"] / (absolute["beta"] + 1e-20),
        "freqs": freqs,
        "psd": psd,
    }


def hjorth_parameters(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    variance = np.var(data, axis=-1)
    diff1 = np.diff(data, axis=-1)
    diff2 = np.diff(diff1, axis=-1)
    mobility = np.sqrt(np.var(diff1, axis=-1) / (variance + 1e-20))
    second_mobility = np.sqrt(np.var(diff2, axis=-1) / (np.var(diff1, axis=-1) + 1e-20))
    complexity = second_mobility / (mobility + 1e-20)
    return variance, mobility, complexity


def time_features(data: np.ndarray) -> dict[str, np.ndarray]:
    activity, mobility, complexity = hjorth_parameters(data)
    centered = data - data.mean(axis=-1, keepdims=True)
    zcr = np.mean(np.diff(np.signbit(centered), axis=-1), axis=-1)
    return {
        "mean": data.mean(axis=-1),
        "std": data.std(axis=-1),
        "rms": np.sqrt(np.mean(data**2, axis=-1)),
        "peak_to_peak": np.ptp(data, axis=-1),
        "skewness": stats.skew(data, axis=-1, bias=False),
        "kurtosis": stats.kurtosis(data, axis=-1, bias=False),
        "zero_crossing_rate": zcr,
        "hjorth_activity": activity,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
    }


def approximate_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    x = np.asarray(x, dtype=float)
    r = float(r if r is not None else 0.2 * (x.std() + 1e-20))
    if len(x) < m + 2:
        return 0.0

    def phi(order: int) -> float:
        windows = np.lib.stride_tricks.sliding_window_view(x, order)
        distances = np.max(np.abs(windows[:, None, :] - windows[None, :, :]), axis=2)
        counts = np.mean(distances <= r, axis=1)
        return float(np.mean(np.log(counts + 1e-20)))

    return phi(m) - phi(m + 1)


def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    x = np.asarray(x, dtype=float)
    r = float(r if r is not None else 0.2 * (x.std() + 1e-20))
    if len(x) < m + 2:
        return 0.0
    a = np.lib.stride_tricks.sliding_window_view(x, m + 1)
    b = np.lib.stride_tricks.sliding_window_view(x, m)
    count_a = np.sum(np.max(np.abs(a[:, None, :] - a[None, :, :]), axis=2) <= r) - len(a)
    count_b = np.sum(np.max(np.abs(b[:, None, :] - b[None, :, :]), axis=2) <= r) - len(b)
    if count_a <= 0 or count_b <= 0:
        return float("inf")
    return float(-math.log(count_a / count_b))


def higuchi_fd(x: np.ndarray, kmax: int = 10) -> float:
    x = np.asarray(x, dtype=float)
    lengths = []
    ks = range(1, min(kmax, max(2, len(x) // 10)) + 1)
    for k in ks:
        lm = []
        for m in range(k):
            indices = np.arange(m, len(x), k)
            if len(indices) < 2:
                continue
            norm = (len(x) - 1) / ((len(indices) - 1) * k)
            lm.append(np.sum(np.abs(np.diff(x[indices]))) * norm / k)
        lengths.append(np.mean(lm) if lm else np.nan)
    valid = np.isfinite(lengths) & (np.asarray(lengths) > 0)
    if valid.sum() < 2:
        return 0.0
    return float(np.polyfit(np.log(1 / np.asarray(list(ks))[valid]), np.log(np.asarray(lengths)[valid]), 1)[0])


def lempel_ziv_complexity(x: np.ndarray) -> float:
    bits = "".join("1" if value > np.median(x) else "0" for value in x)
    if not bits:
        return 0.0
    dictionary: set[str] = set()
    i = 0
    while i < len(bits):
        length = 1
        while i + length <= len(bits) and bits[i : i + length] in dictionary:
            length += 1
        dictionary.add(bits[i : i + length])
        i += length
    return float(len(dictionary) * math.log2(len(bits)) / max(1, len(bits)))


def channel_records(names: list[str], values: dict[str, np.ndarray]) -> dict[str, dict[str, float | None]]:
    records: dict[str, dict[str, float | None]] = {}
    for index, name in enumerate(names):
        records[name] = {}
        for key, array in values.items():
            value = float(np.asarray(array)[index])
            records[name][key] = value if math.isfinite(value) else None
    return records
