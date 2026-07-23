# DeepSeek reproduction protocol

## Scope

This project follows the BrainAgent paper's disclosed evaluation shape:

- 60 reconstructed tasks: 20 each at L1, L2, and L3.
- 10 public recordings: ISRUC Subgroup I subjects I001-I006 and HMC subjects SN001-SN004.
- Five independent runs per subject-task pair, producing 3,000 traces per experiment.
- TCR, R-ACC, TCE, and successful-case latency in minutes, reported per level and overall.
- The nine appendix output-quality cases on ISRUC I001-I005.

The full benchmark JSON claimed as supplementary material is not present on the paper's arXiv record, and no author repository
is linked as of 2026-07-23. `benchmarks/brainagent_60_tasks.json` is therefore a paper-constrained reconstruction. The three
published representative cases are also retained verbatim in `benchmarks/paper_examples.json`.

## DeepSeek experiments

The default comparison keeps the supervisor fixed and changes only the sub-agent:

| Label | Supervisor | Sub-agent | Backend |
|---|---|---|---|
| `deepseek-v4-pro__deepseek-v4-flash` | DeepSeek V4-Pro | DeepSeek V4-Flash | Official API |
| `deepseek-v4-pro__deepseek-r1-distill-qwen-7b` | DeepSeek V4-Pro | DeepSeek-R1-Distill-Qwen-7B | Local Transformers |

The official API currently exposes only `deepseek-v4-flash` and `deepseek-v4-pro`. Its legacy `deepseek-chat` name maps to
V4-Flash, so it is not used as a false V3 baseline. The open DeepSeek-V3.2 checkpoint is 685B parameters and is not deployable
on the available two 32GB V100 GPUs. The local 7B DeepSeek distill is clearly labeled as an earlier, smaller DeepSeek-family
comparison rather than V3.2.

## Metrics

- **TCR:** fraction of executions that finish end to end, contain every required tool, have correct routing, and contain no
  tool/sub-agent/synthesis error.
- **R-ACC:** fraction whose dispatched agent set exactly matches the task's ground-truth OR/AND routing rule.
- **TCE:** required-tool count divided by total executed-tool count, averaged only over successful executions.
- **Latency:** mean end-to-end minutes over successful executions.

Means and population standard deviations are computed across the five repeat-level aggregates.

## Data

Download and checksum the exact public subset:

```bash
python scripts/download_paper_data.py \
  --root /home/quanyj/LIUDEMEI/data/raw/brainagent-paper
```

The downloader uses NEMAR's versioned ISRUC v1.0.1 manifest and PhysioNet HMC v1.1. It is restartable and preserves completed
files.

## Run and resume

```bash
python -m brainagent reproduce \
  --data-root /home/quanyj/LIUDEMEI/data/raw/brainagent-paper \
  --output results/deepseek_reproduction \
  --experiments v4-flash early \
  --repeats 5 \
  --workers 4
```

`records.jsonl` is appended after every case. Re-running the same command skips successful keys and retries prior errors.

For a smoke test:

```bash
python -m brainagent reproduce \
  --suite benchmarks/smoke_3_levels.json \
  --data-root /home/quanyj/LIUDEMEI/data/raw/brainagent-paper \
  --output results/smoke \
  --experiments v4-flash \
  --repeats 1 \
  --subject-ids ISRUC-I001
```

For a same-Supervisor sub-agent comparison:

```bash
python -m brainagent reproduce \
  --suite benchmarks/smoke_3_levels.json \
  --data-root /home/quanyj/LIUDEMEI/data/raw/brainagent-paper \
  --output results/deepseek_subagent_comparison \
  --experiments v4-flash early \
  --repeats 5 \
  --subject-ids ISRUC-I001
```

## Saved outputs

- `records.jsonl`: crash-safe, per-trace records.
- `records.csv`: flattened current record state.
- `metrics.json`: protocol metadata, repeat-level metrics, and mean/std summary.
- `metrics.csv`: table-ready aggregate values.
- `metrics.md`: human-readable table.
- `paper_reference_metrics.json/csv`: the paper's reported DeepSeek-v3.2 row, explicitly marked as a non-reproduced
  reference.
- `runs/<experiment>/<run_id>/`: complete JSONL execution trace, state, result, and image/NumPy artifacts.
- `output_quality.json` and `output_quality.csv`: independent-reference comparison for the nine appendix cases.

The output-quality command disables the feature-sampling shortcut and processes the whole recording. Runtime benchmarks keep
the configurable contiguous-segment shortcut for tractability; it preserves the original sampling interval and therefore
does not introduce the aliasing caused by index decimation.
