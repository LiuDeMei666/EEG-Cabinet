from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from .agent import BrainAgent
from .config import load_config
from .schemas import sanitize
from .signal import normalize_channel
from .tools import _apply_channel_types, _read_annotations, _stage_from_description


BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

QUALITY_QUERIES = {
    1: "Load file_name, retain EEG channels, apply a 0.5-40 Hz bandpass filter, compute frequency features, and report average alpha relative power.",
    2: "Load file_name, select frontal F3 and F4 EEG channels, apply a 1-40 Hz bandpass filter, and compute Alpha/Beta and Theta/Beta ratios.",
    3: "Load file_name, select central C3 and C4 EEG channels, apply a 50 Hz notch and 0.5-45 Hz bandpass, resample to 100 Hz, use the first 90 seconds, and compute Hjorth Mobility and Complexity.",
    4: "Load file_name, select central and occipital EEG channels, apply a 0.5-40 Hz bandpass and 60 Hz notch, resample to 200 Hz, and compute SEF95 for each region.",
    5: "Load file_name, perform sleep staging, and compute whole-night sleep efficiency.",
    6: "Load file_name, retain EEG channels, apply a 0.5-40 Hz bandpass, compute Pearson connectivity, and return the top three channel pairs.",
    7: "Load file_name, select the 110-120 minute segment, compute frequency features, and identify the dominant and secondary EEG bands.",
    8: "Load file_name, retain EEG channels, identify the channel with highest alpha relative power, apply an 8-13 Hz filter, and save the processed signal as subject_process.npy.",
    9: "Load file_name, retain EEG channels, use the first 30 seconds, apply an 8-13 Hz filter, compute Pearson connectivity, and report global synchronization and the top channel pair.",
}


def _read_raw(path: Path) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_edf(path, preload=True, infer_types=True, verbose=False)
    _apply_channel_types(raw, path)
    return raw


def _eeg_names(raw: mne.io.BaseRaw) -> list[str]:
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    return [raw.ch_names[index] for index in picks]


def _select_names(raw: mne.io.BaseRaw, tokens: tuple[str, ...]) -> list[str]:
    return [
        name
        for name in _eeg_names(raw)
        if any(token in normalize_channel(name) for token in tokens)
    ]


def _processed(
    raw: mne.io.BaseRaw,
    names: list[str],
    *,
    bandpass: tuple[float, float] | None = None,
    notch: float | None = None,
    resample: float | None = None,
    crop: tuple[float, float] | None = None,
) -> mne.io.BaseRaw:
    result = raw.copy().pick(names)
    if notch is not None:
        result.notch_filter([notch], verbose=False)
    if bandpass is not None:
        result.filter(*bandpass, verbose=False)
    if resample is not None:
        result.resample(resample, verbose=False)
    if crop is not None:
        result.crop(crop[0], min(crop[1], float(result.times[-1])), include_tmax=False)
    return result


def _spectral(data: np.ndarray, sfreq: float) -> dict[str, Any]:
    nperseg = min(data.shape[-1], max(256, int(round(sfreq * 4))))
    frequencies, psd = sp_signal.welch(data, sfreq, nperseg=nperseg, axis=-1)
    absolute = {}
    for name, (low, high) in BANDS.items():
        mask = (frequencies >= low) & (frequencies < min(high, sfreq / 2))
        absolute[name] = np.trapz(psd[:, mask], frequencies[mask], axis=-1)
    total_mask = (frequencies >= 0.5) & (frequencies < min(45.0, sfreq / 2))
    total = np.trapz(psd[:, total_mask], frequencies[total_mask], axis=-1)
    relative = {name: values / (total + 1e-30) for name, values in absolute.items()}
    cumulative = np.cumsum(psd[:, total_mask], axis=-1)
    cumulative /= cumulative[:, -1:] + 1e-30
    total_frequencies = frequencies[total_mask]
    sef95 = total_frequencies[np.argmax(cumulative >= 0.95, axis=1)]
    return {
        "absolute": absolute,
        "relative": relative,
        "sef95": sef95,
    }


def _hjorth(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = np.diff(data, axis=-1)
    second = np.diff(first, axis=-1)
    variance = np.var(data, axis=-1)
    first_variance = np.var(first, axis=-1)
    second_variance = np.var(second, axis=-1)
    mobility = np.sqrt(first_variance / (variance + 1e-30))
    complexity = np.sqrt(second_variance / (first_variance + 1e-30)) / (mobility + 1e-30)
    return mobility, complexity


def _top_pairs(names: list[str], matrix: np.ndarray, count: int) -> list[str]:
    pairs = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            pairs.append((abs(float(matrix[left, right])), f"{names[left]}-{names[right]}"))
    return [name for _, name in sorted(pairs, reverse=True)[:count]]


def reference_pipeline(eeg_path: Path, annotation_path: Path) -> dict[int, dict[str, Any]]:
    raw = _read_raw(eeg_path)
    eeg_names = _eeg_names(raw)
    frontal = _select_names(raw, ("f3", "f4"))
    central = _select_names(raw, ("c3", "c4"))
    occipital = _select_names(raw, ("o1", "o2"))
    if len(frontal) < 2 or len(central) < 2 or len(occipital) < 2:
        raise ValueError("ISRUC quality evaluation requires bilateral frontal, central, and occipital channels")

    case1_raw = _processed(raw, eeg_names, bandpass=(0.5, 40.0))
    case1 = _spectral(case1_raw.get_data(), float(case1_raw.info["sfreq"]))

    case2_raw = _processed(raw, frontal, bandpass=(1.0, 40.0))
    case2 = _spectral(case2_raw.get_data(), float(case2_raw.info["sfreq"]))
    alpha = case2["absolute"]["alpha"]
    beta = case2["absolute"]["beta"]
    theta = case2["absolute"]["theta"]

    case3_raw = _processed(
        raw,
        central,
        notch=50.0,
        bandpass=(0.5, 45.0),
        resample=100.0,
        crop=(0.0, 90.0),
    )
    mobility, complexity = _hjorth(case3_raw.get_data())

    case4_raw = _processed(
        raw,
        central + occipital,
        bandpass=(0.5, 40.0),
        notch=60.0,
        resample=200.0,
    )
    case4 = _spectral(case4_raw.get_data(), float(case4_raw.info["sfreq"]))
    central_count = len(central)

    annotations = _read_annotations(annotation_path)
    stage_seconds = {"W": 0.0, "N1": 0.0, "N2": 0.0, "N3": 0.0, "R": 0.0}
    for duration, description in zip(annotations.duration, annotations.description):
        stage = _stage_from_description(str(description))
        if stage:
            stage_seconds[stage] += float(duration)
    total = sum(stage_seconds.values())
    sleep_efficiency = 100.0 * (total - stage_seconds["W"]) / max(total, 1e-30)

    case6_raw = _processed(raw, eeg_names, bandpass=(0.5, 40.0))
    case6_corr = np.corrcoef(case6_raw.get_data())

    case7_raw = _processed(raw, eeg_names, crop=(110 * 60, 120 * 60))
    case7 = _spectral(case7_raw.get_data(), float(case7_raw.info["sfreq"]))
    band_values = {
        name: float(np.median(values)) for name, values in case7["absolute"].items()
    }
    ranked_bands = sorted(band_values, key=band_values.get, reverse=True)

    case8 = _spectral(raw.get_data(picks=eeg_names), float(raw.info["sfreq"]))
    best_channel = eeg_names[int(np.argmax(case8["relative"]["alpha"]))]

    case9_raw = _processed(raw, eeg_names, bandpass=(8.0, 13.0), crop=(0.0, 30.0))
    case9_corr = np.corrcoef(case9_raw.get_data())
    upper = np.abs(case9_corr[np.triu_indices_from(case9_corr, k=1)])

    return {
        1: {"alpha_relative_percent": float(np.mean(case1["relative"]["alpha"]) * 100.0)},
        2: {
            "alpha_beta_ratio": float(np.mean(alpha / (beta + 1e-30))),
            "theta_beta_ratio": float(np.mean(theta / (beta + 1e-30))),
        },
        3: {
            "hjorth_mobility": float(np.mean(mobility)),
            "hjorth_complexity": float(np.mean(complexity)),
        },
        4: {
            "sef95_central": float(np.mean(case4["sef95"][:central_count])),
            "sef95_occipital": float(np.mean(case4["sef95"][central_count:])),
        },
        5: {"sleep_efficiency_percent": sleep_efficiency},
        6: {"top3_pairs": _top_pairs(eeg_names, case6_corr, 3)},
        7: {"dominant_band": ranked_bands[0], "secondary_band": ranked_bands[1]},
        8: {"selected_channel": best_channel, "file_status": "Pass"},
        9: {
            "global_synchronization": float(np.mean(upper)),
            "top_pair": _top_pairs(eeg_names, case9_corr, 1)[0],
        },
    }


def _tool_results(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    output = {}
    for item in result["trace"]:
        if item.get("event") == "tool_end":
            output[item["tool"]] = item["result"]
    return output


def _feature_records(tool_results: dict[str, dict[str, Any]], domain: str) -> dict[str, Any]:
    return tool_results["EEGFeatureAnalysis"][domain]


def extract_agent_output(case_number: int, result: dict[str, Any]) -> dict[str, Any]:
    tools = _tool_results(result)
    if case_number == 1:
        records = _feature_records(tools, "freq_domain")
        return {
            "alpha_relative_percent": float(
                np.mean([row["relative_alpha"] for row in records.values()]) * 100.0
            )
        }
    if case_number == 2:
        if "EEGFeatureAnalysis" in tools:
            records = _feature_records(tools, "freq_domain")
            return {
                "alpha_beta_ratio": float(
                    np.mean(
                        [
                            row["absolute_alpha"] / max(row["absolute_beta"], 1e-30)
                            for row in records.values()
                        ]
                    )
                ),
                "theta_beta_ratio": float(
                    np.mean([row["theta_beta_ratio"] for row in records.values()])
                ),
            }
        biomarkers = tools["EmotionBiomarkerExtractor"]["per_channel"]
        return {
            "alpha_beta_ratio": float(
                np.mean(
                    [
                        1.0 / max(row["beta_alpha_ratio"], 1e-30)
                        for row in biomarkers.values()
                    ]
                )
            ),
            "theta_beta_ratio": float(
                np.mean([row["theta_beta_ratio"] for row in biomarkers.values()])
            ),
        }
    if case_number == 3:
        records = _feature_records(tools, "time_domain")
        return {
            "hjorth_mobility": float(np.mean([row["hjorth_mobility"] for row in records.values()])),
            "hjorth_complexity": float(np.mean([row["hjorth_complexity"] for row in records.values()])),
        }
    if case_number == 4:
        records = _feature_records(tools, "freq_domain")
        central = [row["sef95_hz"] for name, row in records.items() if any(x in normalize_channel(name) for x in ("c3", "c4"))]
        occipital = [row["sef95_hz"] for name, row in records.items() if any(x in normalize_channel(name) for x in ("o1", "o2"))]
        return {
            "sef95_central": float(np.mean(central)),
            "sef95_occipital": float(np.mean(occipital)),
        }
    if case_number == 5:
        return {
            "sleep_efficiency_percent": float(
                tools["SleepReportGenerator"]["sleep_efficiency_percent"]
            )
        }
    if case_number in {6, 9}:
        connectivity = _feature_records(tools, "connectivity")
        names = connectivity["channels"]
        matrix = np.asarray(connectivity["pearson"], dtype=float)
        if case_number == 6:
            return {"top3_pairs": _top_pairs(names, matrix, 3)}
        upper = np.abs(matrix[np.triu_indices_from(matrix, k=1)])
        return {
            "global_synchronization": float(np.mean(upper)),
            "top_pair": _top_pairs(names, matrix, 1)[0],
        }
    if case_number == 7:
        records = _feature_records(tools, "freq_domain")
        values = {
            band: float(np.mean([row[f"absolute_{band}"] for row in records.values()]))
            for band in BANDS
        }
        ranked = sorted(values, key=values.get, reverse=True)
        return {"dominant_band": ranked[0], "secondary_band": ranked[1]}
    if case_number == 8:
        saver = tools["EEGSaver"]
        artifact = Path(saver["artifact"])
        return {
            "selected_channel": saver.get("channels", [None])[0],
            "file_status": "Pass" if artifact.is_file() and artifact.suffix == ".npy" else "Fail",
        }
    raise ValueError(case_number)


def _comparison(reference: dict[str, Any], predicted: dict[str, Any]) -> dict[str, Any]:
    fields = {}
    for name, expected in reference.items():
        actual = predicted.get(name)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            absolute = abs(float(actual) - float(expected)) if actual is not None else float("nan")
            fields[name] = {
                "reference": expected,
                "predicted": actual,
                "absolute_error": absolute,
                "relative_error": absolute / max(abs(float(expected)), 1e-30),
            }
        else:
            fields[name] = {
                "reference": expected,
                "predicted": actual,
                "exact_match": actual == expected,
            }
    return fields


def _load_quality_records(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[(str(record["subject_id"]), int(record["case"]))] = record
    return latest


def _append_quality_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(sanitize(record), ensure_ascii=False) + "\n")
        handle.flush()


def run_output_quality(
    config_path: str | Path,
    subjects_path: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    subjects = [
        item
        for item in json.loads(Path(subjects_path).read_text(encoding="utf-8"))
        if item["dataset"] == "ISRUC-I"
    ][:5]
    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    references_dir = output_dir / "references"
    references_dir.mkdir(parents=True, exist_ok=True)
    latest = _load_quality_records(records_path)
    config["runtime"]["runs_dir"] = str(output_dir / "runs")
    config["llm"]["supervisor_model"] = "deepseek-v4-pro"
    config["llm"]["subagent_model"] = "deepseek-v4-flash"
    # Appendix output-quality cases compare numerical values against an
    # independent whole-recording reference, so disable the runtime shortcut.
    config["tools"]["feature_max_samples"] = 20_000_000
    agent = BrainAgent(config)
    for subject in subjects:
        pending = [
            case_number
            for case_number in QUALITY_QUERIES
            if latest.get((subject["id"], case_number), {}).get("status") != "ok"
        ]
        if not pending:
            continue
        eeg = data_root / subject["eeg"]
        annotation = data_root / subject["annotation"]
        reference_path = references_dir / f"{subject['id']}.json"
        if reference_path.exists():
            references = {
                int(key): value
                for key, value in json.loads(
                    reference_path.read_text(encoding="utf-8")
                ).items()
            }
        else:
            references = reference_pipeline(eeg, annotation)
            reference_path.write_text(
                json.dumps(sanitize(references), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        for case_number in pending:
            query_template = QUALITY_QUERIES[case_number]
            query = query_template.replace("file_name", eeg.name)
            try:
                agent.history.clear()
                result = agent.run(query, eeg, annotation)
                predicted = extract_agent_output(case_number, result)
                comparison = _comparison(references[case_number], predicted)
                status = "ok"
                error = None
                run_id = result["run_id"]
            except Exception as exc:
                predicted = {}
                comparison = _comparison(references[case_number], predicted)
                status = "error"
                error = f"{type(exc).__name__}: {exc}"
                run_id = None
            record = {
                "subject_id": subject["id"],
                "case": case_number,
                "status": status,
                "query": query,
                "reference": references[case_number],
                "predicted": predicted,
                "comparison": comparison,
                "run_id": run_id,
                "error": error,
            }
            latest[(subject["id"], case_number)] = record
            _append_quality_record(records_path, record)
    records = sorted(
        latest.values(), key=lambda record: (record["subject_id"], int(record["case"]))
    )
    numeric_errors = []
    exact = []
    for record in records:
        for field in record["comparison"].values():
            if "absolute_error" in field and math.isfinite(field["absolute_error"]):
                numeric_errors.append(field["absolute_error"])
            if "exact_match" in field:
                exact.append(bool(field["exact_match"]))
    summary = {
        "model": "deepseek-v4-pro supervisor + deepseek-v4-flash sub-agent",
        "signal_processing_mode": "whole-recording exact mode (feature_max_samples=20,000,000)",
        "subjects": len(subjects),
        "cases_per_subject": len(QUALITY_QUERIES),
        "executions": len(records),
        "successful_extractions": sum(record["status"] == "ok" for record in records),
        "numeric_mae_across_reported_fields": float(np.mean(numeric_errors)) if numeric_errors else None,
        "categorical_or_sequence_exact_accuracy": float(np.mean(exact)) if exact else None,
        "records": records,
    }
    (output_dir / "output_quality.json").write_text(
        json.dumps(sanitize(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    flat = []
    for record in records:
        for name, comparison in record["comparison"].items():
            flat.append(
                {
                    "subject_id": record["subject_id"],
                    "case": record["case"],
                    "field": name,
                    "status": record["status"],
                    **comparison,
                }
            )
    pd.DataFrame(flat).to_csv(output_dir / "output_quality.csv", index=False)
    return summary
