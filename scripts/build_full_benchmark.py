from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CASES: list[dict[str, Any]] = []


def add(
    level: str,
    number: int,
    query: str,
    routing: list[list[str]],
    tools: list[str],
    *,
    query_by_dataset: dict[str, str] | None = None,
) -> None:
    item: dict[str, Any] = {
        "id": f"{level}_{number:03d}",
        "difficulty": level,
        "query": query,
        "input_file": ["file_name"],
        "ground_truth": {"routing": routing, "must_have_tools": tools},
        "expected_tool_order": tools,
    }
    if query_by_dataset:
        item["query_by_dataset"] = query_by_dataset
    CASES.append(item)


COMMON = [["SleepAgent", "EmotionAgent"]]
SLEEP = [["SleepAgent"]]
EMOTION = [["EmotionAgent"]]
BOTH = [["SleepAgent"], ["EmotionAgent"]]

# L1: explicit atomic/few-step capabilities.
add("L1", 1, "Load the file_name EEG file.", COMMON, ["EEGFileLoader"])
add(
    "L1",
    2,
    "Load the file_name file, extract the first 30 seconds of EEG signals, and visualize the raw waveforms.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGPloter"],
)
add("L1", 3, "Load file_name and check its EEG data quality.", COMMON, ["EEGFileLoader", "EEGQualityAssessor"])
add(
    "L1",
    4,
    "Load file_name and apply a 0.5-40 Hz bandpass filter.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor"],
)
add(
    "L1",
    5,
    "Load file_name and extract frequency-domain EEG features.",
    COMMON,
    ["EEGFileLoader", "EEGFeatureAnalysis"],
)
add(
    "L1",
    6,
    "Load file_name and compute all nonlinear EEG complexity features.",
    COMMON,
    ["EEGFileLoader", "EEGFeatureAnalysis"],
)
add(
    "L1",
    7,
    "Load file_name and plot the EEG channel connectivity matrix.",
    COMMON,
    ["EEGFileLoader", "EEGPloter"],
)
add(
    "L1",
    8,
    "Load file_name and save the current EEG to processed_eeg.npy.",
    COMMON,
    ["EEGFileLoader", "EEGSaver"],
)
add("L1", 9, "Load file_name and perform sleep staging.", SLEEP, ["EEGFileLoader", "SleepStager"])
add(
    "L1",
    10,
    "Load file_name, perform sleep staging, and visualize the hypnogram.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepHypnogramsPloter"],
)
add(
    "L1",
    11,
    "Load file_name and detect sleep spindles.",
    SLEEP,
    ["EEGFileLoader", "SleepSpindleDetector"],
)
add(
    "L1",
    12,
    "Load file_name and detect K-complexes without plotting them.",
    SLEEP,
    ["EEGFileLoader", "SleepKComplexDetector"],
)
add(
    "L1",
    13,
    "Load file_name, stage sleep, and detect N3 slow waves.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepSlowWaveDetector"],
)
add(
    "L1",
    14,
    "Load file_name and visualize a whole-night sleep spectrogram.",
    SLEEP,
    ["EEGFileLoader", "SleepSpectrogramPloter"],
)
add(
    "L1",
    15,
    "Load file_name, stage sleep, and generate a sleep architecture report.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepReportGenerator"],
)
add(
    "L1",
    16,
    "Load file_name and calculate frontal alpha asymmetry using F3-A2 as the left channel and F4-A1 as the right channel.",
    EMOTION,
    ["EEGFileLoader", "EmotionFAAAnalyzer"],
    query_by_dataset={
        "HMC": "Load file_name and calculate the hemispheric alpha-asymmetry proxy using C3-M2 as the left channel and C4-M1 as the right channel."
    },
)
add(
    "L1",
    17,
    "Load file_name and extract BAR, TBR, TAR, and alpha peak frequency emotion biomarkers.",
    EMOTION,
    ["EEGFileLoader", "EmotionBiomarkerExtractor"],
)
add(
    "L1",
    18,
    "Load file_name and analyze emotional stability.",
    EMOTION,
    ["EEGFileLoader", "EmotionStabilityAnalyzer"],
)
add(
    "L1",
    19,
    "Load file_name and calculate mental workload and fatigue trends.",
    EMOTION,
    ["EEGFileLoader", "MentalWorkloadCalculator"],
)
add(
    "L1",
    20,
    "Load file_name, crop the first 60 seconds, and save 30-second slices to first_minute.npy.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGSaver"],
)

# L2: longer dependency-aware workflows within one domain.
add(
    "L2",
    1,
    "Load file_name, check data quality first, perform 0.5-40 Hz bandpass filtering, then extract time-domain features, and finally plot the PSD.",
    COMMON,
    ["EEGFileLoader", "EEGQualityAssessor", "EEGPreprocessor", "EEGFeatureAnalysis", "EEGPloter"],
)
add(
    "L2",
    2,
    "Load file_name, perform sleep staging, detect spindles in N2/N3, and generate a sleep summary report.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepSpindleDetector", "SleepReportGenerator"],
)
add(
    "L2",
    3,
    "Load file_name, stage sleep, detect and plot K-complexes, then generate the sleep report.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepKComplexDetector", "SleepReportGenerator"],
)
add(
    "L2",
    4,
    "Load file_name, stage sleep, detect N3 slow waves, and summarize restorative sleep.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepSlowWaveDetector", "SleepReportGenerator"],
)
add(
    "L2",
    5,
    "Load file_name, stage sleep, detect cortical arousals, and generate a fragmentation report.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepArousalDetector", "SleepReportGenerator"],
)
add(
    "L2",
    6,
    "Load file_name, perform sleep staging, and visualize both the hypnogram and whole-night spectrogram.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepHypnogramsPloter", "SleepSpectrogramPloter"],
)
add(
    "L2",
    7,
    "Load file_name, stage sleep, detect spindles, K-complexes, and arousals, then assess sleep-disorder risks.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepSpindleDetector", "SleepKComplexDetector", "SleepArousalDetector", "SleepDisorderRiskAssessor"],
)
add(
    "L2",
    8,
    "Load file_name, check quality, apply a 0.5-40 Hz filter, stage sleep, and generate the sleep report.",
    SLEEP,
    ["EEGFileLoader", "EEGQualityAssessor", "EEGPreprocessor", "SleepStager", "SleepReportGenerator"],
)
add(
    "L2",
    9,
    "Load file_name, select the 110-120 minute segment, and determine its frequency-domain features.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGFeatureAnalysis"],
)
add(
    "L2",
    10,
    "Load file_name, apply a 0.5-40 Hz bandpass filter, compute connectivity features, and plot the connectivity matrix.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGFeatureAnalysis", "EEGPloter"],
)
add(
    "L2",
    11,
    "Load file_name, use the first 90 seconds, resample to 100 Hz, and compute time-domain Hjorth features.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGFeatureAnalysis"],
)
add(
    "L2",
    12,
    "Load file_name, apply a 50 Hz notch and 0.5-45 Hz bandpass filter, resample to 100 Hz, then compute frequency features.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGFeatureAnalysis"],
)
add(
    "L2",
    13,
    "Load file_name, apply an 8-13 Hz alpha filter, plot the PSD, and save the processed signal as subject_process.npy.",
    COMMON,
    ["EEGFileLoader", "EEGPreprocessor", "EEGPloter", "EEGSaver"],
)
add(
    "L2",
    14,
    "Load file_name, extract emotion biomarkers, then analyze mental workload and fatigue accumulation.",
    EMOTION,
    ["EEGFileLoader", "EmotionBiomarkerExtractor", "MentalWorkloadCalculator"],
)
add(
    "L2",
    15,
    "Load file_name, calculate alpha asymmetry with F3-A2 and F4-A1, and analyze emotional stability.",
    EMOTION,
    ["EEGFileLoader", "EmotionFAAAnalyzer", "EmotionStabilityAnalyzer"],
    query_by_dataset={
        "HMC": "Load file_name, calculate hemispheric alpha asymmetry with C3-M2 and C4-M1, and analyze emotional stability."
    },
)
add(
    "L2",
    16,
    "Load file_name, extract emotion biomarkers, calculate workload trends, and synthesize mental-health risk proxies.",
    EMOTION,
    ["EEGFileLoader", "EmotionBiomarkerExtractor", "MentalWorkloadCalculator", "MentalHealthRiskAssessor"],
)
add(
    "L2",
    17,
    "Load file_name, calculate alpha asymmetry with F3-A2/F4-A1, extract spectral biomarkers, and assess mental-health risks.",
    EMOTION,
    ["EEGFileLoader", "EmotionFAAAnalyzer", "EmotionBiomarkerExtractor", "MentalHealthRiskAssessor"],
    query_by_dataset={
        "HMC": "Load file_name, calculate hemispheric alpha asymmetry with C3-M2/C4-M1, extract spectral biomarkers, and assess mental-health risks."
    },
)
add(
    "L2",
    18,
    "Load file_name, analyze emotional stability and workload trends, then assess depression, anxiety, and burnout risk proxies.",
    EMOTION,
    ["EEGFileLoader", "EmotionStabilityAnalyzer", "MentalWorkloadCalculator", "MentalHealthRiskAssessor"],
)
add(
    "L2",
    19,
    "Load file_name, apply an 8-13 Hz filter, visualize the PSD, and analyze emotional stability complexity.",
    EMOTION,
    ["EEGFileLoader", "EEGPreprocessor", "EEGPloter", "EmotionStabilityAnalyzer"],
)
add(
    "L2",
    20,
    "Load file_name, check quality, apply a 0.5-40 Hz filter, extract emotion biomarkers, analyze stability, and assess mental-health risks.",
    EMOTION,
    ["EEGFileLoader", "EEGQualityAssessor", "EEGPreprocessor", "EmotionBiomarkerExtractor", "EmotionStabilityAnalyzer", "MentalHealthRiskAssessor"],
)

# L3: abstract intent reasoning and cross-domain collaboration.
add(
    "L3",
    1,
    "Load file_name: visualize the PSD distribution in the alpha band, analyze emotional-stability complexity, and examine the sleep architecture report to assess ease of falling asleep.",
    BOTH,
    ["EEGFileLoader", "EEGPreprocessor", "EEGPloter", "EmotionStabilityAnalyzer", "SleepStager", "SleepReportGenerator"],
)
add(
    "L3",
    2,
    "Assess whether this recording supports an anxiety-induced insomnia profile, combining sleep continuity with emotional regulation and stress biomarkers.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepReportGenerator", "EmotionBiomarkerExtractor", "EmotionStabilityAnalyzer", "MentalHealthRiskAssessor"],
)
add(
    "L3",
    3,
    "Investigate whether restless fragmented sleep is accompanied by elevated stress and unstable mood.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepArousalDetector", "SleepReportGenerator", "EmotionBiomarkerExtractor", "EmotionStabilityAnalyzer"],
)
add(
    "L3",
    4,
    "Evaluate whether burnout-like fatigue is associated with poor restorative deep sleep.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepSlowWaveDetector", "SleepReportGenerator", "MentalWorkloadCalculator", "EmotionStabilityAnalyzer", "MentalHealthRiskAssessor"],
)
add(
    "L3",
    5,
    "Give a research-only assessment of cognitive fatigue together with sleep fragmentation and architecture.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepArousalDetector", "SleepReportGenerator", "MentalWorkloadCalculator", "EmotionBiomarkerExtractor"],
)
add(
    "L3",
    6,
    "Screen this night for microstructure changes relevant to neurodegeneration and relate them to emotional stability.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepSpindleDetector", "SleepKComplexDetector", "SleepArousalDetector", "SleepDisorderRiskAssessor", "EmotionStabilityAnalyzer"],
)
add(
    "L3",
    7,
    "Perform a comprehensive research-only sleep disorder risk assessment for this recording.",
    SLEEP,
    ["EEGFileLoader", "SleepStager", "SleepSpindleDetector", "SleepKComplexDetector", "SleepArousalDetector", "SleepDisorderRiskAssessor"],
)
add(
    "L3",
    8,
    "Perform a comprehensive research-only mental-health assessment for depression, anxiety, and burnout.",
    EMOTION,
    ["EEGFileLoader", "EmotionBiomarkerExtractor", "EmotionStabilityAnalyzer", "MentalWorkloadCalculator", "MentalHealthRiskAssessor"],
)
add(
    "L3",
    9,
    "Assess whether sleep debt and fragmented architecture could be contributing to emotional instability.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepArousalDetector", "SleepReportGenerator", "EmotionStabilityAnalyzer", "MentalWorkloadCalculator"],
)
add(
    "L3",
    10,
    "Assess fitness for sustained cognitive work by jointly reviewing sleep quality, fatigue accumulation, and workload proxies.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepReportGenerator", "MentalWorkloadCalculator", "EmotionBiomarkerExtractor"],
)
add(
    "L3",
    11,
    "Investigate a withdrawal-valence insomnia profile using hemispheric alpha asymmetry and sleep-onset metrics.",
    BOTH,
    ["EEGFileLoader", "EmotionFAAAnalyzer", "EmotionBiomarkerExtractor", "SleepStager", "SleepReportGenerator"],
    query_by_dataset={
        "ISRUC-I": "Investigate a withdrawal-valence insomnia profile using F3-A2/F4-A1 alpha asymmetry and sleep-onset metrics.",
        "HMC": "Investigate a hemispheric-asymmetry insomnia profile using C3-M2/C4-M1 alpha asymmetry and sleep-onset metrics."
    },
)
add(
    "L3",
    12,
    "Assess restorative sleep adequacy and whether EEG stress-arousal biomarkers are elevated.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepSlowWaveDetector", "SleepReportGenerator", "EmotionBiomarkerExtractor"],
)
add(
    "L3",
    13,
    "Explore a narcolepsy-like early-REM and daytime-drowsiness profile using available sleep and fatigue proxies.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepReportGenerator", "EmotionBiomarkerExtractor", "MentalWorkloadCalculator"],
)
add(
    "L3",
    14,
    "Relate hemispheric alpha asymmetry to sleep-onset difficulty and mood stability.",
    BOTH,
    ["EEGFileLoader", "EmotionFAAAnalyzer", "EmotionStabilityAnalyzer", "SleepStager", "SleepReportGenerator"],
    query_by_dataset={
        "ISRUC-I": "Relate F3-A2/F4-A1 alpha asymmetry to sleep-onset difficulty and mood stability.",
        "HMC": "Relate C3-M2/C4-M1 hemispheric alpha asymmetry to sleep-onset difficulty and mood stability."
    },
)
add(
    "L3",
    15,
    "Assess whether frequent cortical arousals coexist with emotional instability and anxiety-related biomarkers.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepArousalDetector", "EmotionStabilityAnalyzer", "EmotionBiomarkerExtractor", "MentalHealthRiskAssessor"],
)
add(
    "L3",
    16,
    "Prepare a reproducible alpha-band artifact and combine its spectral interpretation with a sleep architecture assessment.",
    BOTH,
    ["EEGFileLoader", "EEGPreprocessor", "EEGPloter", "EEGSaver", "EmotionBiomarkerExtractor", "SleepStager", "SleepReportGenerator"],
)
add(
    "L3",
    17,
    "Run a quality-gated comprehensive analysis of sleep continuity, workload, and emotional regulation.",
    BOTH,
    ["EEGFileLoader", "EEGQualityAssessor", "SleepStager", "SleepReportGenerator", "MentalWorkloadCalculator", "EmotionStabilityAnalyzer"],
)
add(
    "L3",
    18,
    "Create a visual research dashboard showing sleep architecture, whole-night spectral dynamics, and emotion-related PSD information.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepHypnogramsPloter", "SleepSpectrogramPloter", "EEGPloter", "EmotionBiomarkerExtractor"],
)
add(
    "L3",
    19,
    "Determine whether reduced deep-sleep slow waves and progressive fatigue support a burnout-like profile.",
    BOTH,
    ["EEGFileLoader", "SleepStager", "SleepSlowWaveDetector", "SleepReportGenerator", "MentalWorkloadCalculator", "EmotionStabilityAnalyzer", "MentalHealthRiskAssessor"],
)
add(
    "L3",
    20,
    "Produce a comprehensive research-only brain-health summary integrating signal quality, sleep disorder proxies, emotional stability, workload, and mental-health risk.",
    BOTH,
    ["EEGFileLoader", "EEGQualityAssessor", "SleepStager", "SleepSpindleDetector", "SleepKComplexDetector", "SleepArousalDetector", "SleepDisorderRiskAssessor", "EmotionBiomarkerExtractor", "EmotionStabilityAnalyzer", "MentalWorkloadCalculator", "MentalHealthRiskAssessor"],
)


def main() -> int:
    if len(CASES) != 60:
        raise RuntimeError(f"Expected 60 cases, found {len(CASES)}")
    counts = {level: sum(case["difficulty"] == level for case in CASES) for level in ("L1", "L2", "L3")}
    if counts != {"L1": 20, "L2": 20, "L3": 20}:
        raise RuntimeError(counts)
    output = Path(__file__).resolve().parents[1] / "benchmarks" / "brainagent_60_tasks.json"
    output.write_text(json.dumps(CASES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
