from __future__ import annotations

from pathlib import Path

from brainagent.agent import BrainAgent, _tool_result_for_llm
from brainagent.benchmark import run_suite
from brainagent.llm import RuleBasedMockClient
from brainagent.reproduction import _write_outputs, aggregate

from conftest import EmptyRAG, PROJECT_ROOT


def test_high_level_multi_agent_run(test_config, eeg_file):
    agent = BrainAgent(test_config, llm_client=RuleBasedMockClient(), rag=EmptyRAG())
    query = (
        f"Load {eeg_file.name}. Analyze Mental Fatigue Workload and Emotional Stability and detect "
        "deep sleep (N3 Slow Waves) and sleep efficiency to assess restorative sleep."
    )
    result = agent.run(query, eeg_file)
    assert [item["target_agent"] for item in result["dispatch"]["task_queue"]] == [
        "EmotionAgent",
        "SleepAgent",
    ]
    tools = [item["tool"] for item in result["trace"] if item["event"] == "tool_end"]
    assert tools == [
        "EEGFileLoader",
        "MentalWorkloadCalculator",
        "EmotionStabilityAnalyzer",
        "SleepStager",
        "SleepSlowWaveDetector",
        "SleepReportGenerator",
    ]
    assert Path(test_config["runtime"]["runs_dir"], result["run_id"], "result.json").is_file()


def test_all_six_paper_examples(test_config, eeg_file):
    agent = BrainAgent(test_config, llm_client=RuleBasedMockClient(), rag=EmptyRAG())
    summary = run_suite(agent, PROJECT_ROOT / "benchmarks" / "paper_examples.json", eeg_file)
    assert summary["case_count"] == 6
    assert summary["task_completion_rate"] == 1.0
    assert summary["routing_accuracy"] == 1.0


def test_reproduction_aggregation_reports_paper_metrics():
    records = []
    for repeat in (1, 2):
        for difficulty in ("L1", "L2", "L3"):
            records.append(
                {
                    "experiment": "deepseek-test",
                    "repeat": repeat,
                    "difficulty": difficulty,
                    "completed": difficulty != "L3",
                    "routing_ok": True,
                    "tool_call_efficiency": 0.8,
                    "latency_seconds": 60.0,
                }
            )
    summary = aggregate(records)
    overall = next(row for row in summary["rows"] if row["level"] == "Overall")
    assert overall["TCR_mean"] == 2 / 3
    assert overall["R-ACC_mean"] == 1.0
    assert overall["TCE_mean"] == 0.8
    assert overall["Latency_min_mean"] == 1.0


def test_feature_results_are_compacted_before_llm_reporting():
    result = {
        "feature_type": "time_domain",
        "channels": ["C3", "C4"],
        "time_domain": {
            "C3": {"mean": 1.0, "std": 2.0},
            "C4": {"mean": 3.0, "std": 4.0},
        },
    }
    compact = _tool_result_for_llm("EEGFeatureAnalysis", result)
    metrics = compact["time_domain"]["metrics_across_channels"]
    assert metrics["mean"]["mean"] == 2.0
    assert metrics["std"]["maximum"] == 4.0
    assert "C3" not in compact["time_domain"]


def test_saved_metrics_include_paper_deepseek_reference(tmp_path):
    records = [
        {
            "experiment": "deepseek-test",
            "repeat": 1,
            "difficulty": "L1",
            "completed": True,
            "routing_ok": True,
            "tool_call_efficiency": 1.0,
            "latency_seconds": 60.0,
        }
    ]
    summary = aggregate(
        records,
        run_selection={
            "tasks": 1,
            "subjects": 1,
            "repeats": 1,
            "experiments": ["deepseek-test"],
            "expected_traces_per_experiment": 1,
        },
    )
    _write_outputs(tmp_path, records, summary)
    assert (tmp_path / "paper_reference_metrics.json").is_file()
    markdown = (tmp_path / "metrics.md").read_text(encoding="utf-8")
    assert "DeepSeek-v3.2" in markdown
    assert "This run: 1 tasks × 1 subjects × 1 repeats." in markdown
