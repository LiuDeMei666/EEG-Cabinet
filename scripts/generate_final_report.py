from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(row: dict[str, Any], name: str) -> str:
    mean = row.get(f"{name}_mean")
    std = row.get(f"{name}_std")
    if mean is None:
        return "n/a"
    return f"{mean:.3f}" if std is None else f"{mean:.3f}±{std:.3f}"


def _rows_table(rows: list[dict[str, Any]]) -> list[str]:
    output = [
        "| Experiment | Level | TCR | R-ACC | TCE | Latency (min) | Executions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        output.append(
            f"| {row['experiment']} | {row['level']} | {_metric(row, 'TCR')} | "
            f"{_metric(row, 'R-ACC')} | {_metric(row, 'TCE')} | "
            f"{_metric(row, 'Latency_min')} | {row['case_executions']} |"
        )
    return output


def generate(
    full_dir: Path,
    comparison_dir: Path,
    quality_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    full = _read(full_dir / "metrics.json")
    comparison = _read(comparison_dir / "metrics.json")
    quality = _read(quality_dir / "output_quality.json")
    reference = _read(full_dir / "paper_reference_metrics.json")
    consolidated = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "full": full.get("run_selection"),
            "comparison": comparison.get("run_selection"),
            "output_quality_executions": quality.get("executions"),
        },
        "full_metrics": full["rows"],
        "subagent_comparison_metrics": comparison["rows"],
        "output_quality": {
            key: quality.get(key)
            for key in (
                "model",
                "signal_processing_mode",
                "subjects",
                "cases_per_subject",
                "executions",
                "successful_extractions",
                "numeric_mae_across_reported_fields",
                "categorical_or_sequence_exact_accuracy",
            )
        },
        "paper_reference": reference,
        "limitations": [
            "The complete author task JSON and source implementation were not released.",
            "The 60-task suite is a paper-constrained reconstruction.",
            "The local early comparison is DeepSeek-R1-Distill-Qwen-7B, not the unavailable DeepSeek-v3.2 API model.",
            "All clinical-looking interpretations are research-use only and not medical diagnoses.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    (output_path.parent / "consolidated_metrics.json").write_text(
        json.dumps(consolidated, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    quality_values = consolidated["output_quality"]
    lines = [
        "# BrainAgent DeepSeek reproduction report",
        "",
        f"Generated: {consolidated['generated_at']}",
        "",
        "## Full reconstructed paper protocol",
        "",
        *_rows_table(full["rows"]),
        "",
        "## Controlled sub-agent comparison",
        "",
        "The Supervisor is fixed to DeepSeek V4-Pro; only the sub-agent changes.",
        "",
        *_rows_table(comparison["rows"]),
        "",
        "## Nine-case output-quality evaluation",
        "",
        f"- Subjects: {quality_values['subjects']}",
        f"- Executions: {quality_values['executions']}",
        f"- Successful extractions: {quality_values['successful_extractions']}",
        f"- Numeric MAE across reported fields: {quality_values['numeric_mae_across_reported_fields']}",
        f"- Categorical/sequence exact accuracy: {quality_values['categorical_or_sequence_exact_accuracy']}",
        f"- Mode: {quality_values['signal_processing_mode']}",
        "",
        "## Paper-reported DeepSeek-v3.2 reference",
        "",
        "This is a reference row, not a reproduced result.",
        "",
        "| Level | TCR | R-ACC | TCE | Latency (min) |",
        "|---|---:|---:|---:|---:|",
    ]
    for level, values in reference["levels"].items():
        latency = values.get("Latency_min")
        lines.append(
            f"| {level} | {_metric(values, 'TCR')} | {_metric(values, 'R-ACC')} | "
            f"{_metric(values, 'TCE')} | "
            f"{f'{latency:.2f}' if latency is not None else 'n/a'} |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in consolidated["limitations"])
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return consolidated


def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidate completed BrainAgent result folders")
    parser.add_argument("--full", required=True)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--quality", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    summary = generate(
        Path(args.full).resolve(),
        Path(args.comparison).resolve(),
        Path(args.quality).resolve(),
        Path(args.output).resolve(),
    )
    print(json.dumps(summary["scope"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
