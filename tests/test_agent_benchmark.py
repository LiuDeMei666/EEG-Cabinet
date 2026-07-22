from __future__ import annotations

from pathlib import Path

from brainagent.agent import BrainAgent
from brainagent.benchmark import run_suite
from brainagent.llm import RuleBasedMockClient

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

