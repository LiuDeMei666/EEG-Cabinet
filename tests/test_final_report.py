from __future__ import annotations

import json

from scripts.generate_final_report import generate


def test_generate_consolidated_report(tmp_path):
    full = tmp_path / "full"
    comparison = tmp_path / "comparison"
    quality = tmp_path / "quality"
    for path in (full, comparison, quality):
        path.mkdir()
    metric_row = {
        "experiment": "deepseek-test",
        "level": "Overall",
        "TCR_mean": 1.0,
        "TCR_std": 0.0,
        "R-ACC_mean": 1.0,
        "R-ACC_std": 0.0,
        "TCE_mean": 1.0,
        "TCE_std": 0.0,
        "Latency_min_mean": 1.0,
        "Latency_min_std": 0.0,
        "case_executions": 1,
    }
    metrics = {"run_selection": {"tasks": 1}, "rows": [metric_row]}
    (full / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (comparison / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    reference = {
        "model": "DeepSeek-v3.2",
        "levels": {"Overall": {"TCR_mean": 0.86}},
    }
    (full / "paper_reference_metrics.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    output_quality = {
        "model": "test",
        "signal_processing_mode": "exact",
        "subjects": 1,
        "cases_per_subject": 9,
        "executions": 9,
        "successful_extractions": 9,
        "numeric_mae_across_reported_fields": 0.0,
        "categorical_or_sequence_exact_accuracy": 1.0,
    }
    (quality / "output_quality.json").write_text(
        json.dumps(output_quality), encoding="utf-8"
    )
    output = tmp_path / "report.md"
    consolidated = generate(full, comparison, quality, output)
    assert consolidated["scope"]["output_quality_executions"] == 9
    assert "DeepSeek-v3.2" in output.read_text(encoding="utf-8")
    assert (tmp_path / "consolidated_metrics.json").is_file()
