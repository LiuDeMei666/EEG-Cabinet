# EEG-Cabinet

**EEG-Cabinet** extends the local BrainAgent reproduction with an independent
Planner-Verifier-Repair execution gate for agent-generated EEG workflows. The
original `BrainAgent` directory remains unchanged; this project lives at:

```text
/home/quanyj/LIUDEMEI/projects/EEG/EEG-Cabinet
```

The v0.1 implementation adds:

- a machine-readable EEG Workflow Constitution;
- state contracts for all 20 inherited BrainAgent tools;
- a mandatory Prime Minister review with `APPROVE`, `AMEND`, and `VETO`;
- deterministic prerequisite insertion, conservative argument repair, and
  EEG-specific signal checks;
- a 24-case smoke benchmark covering valid, repairable, and veto workflows;
- traceable repair actions, repair cost, deferred data checks, and governance
  metrics in each run.

Run the current smoke benchmark:

```bash
source /home/quanyj/huguoqiang/anaconda3/bin/activate EEG_M
cd /home/quanyj/LIUDEMEI/projects/EEG/EEG-Cabinet
python -m brainagent reliability-benchmark
python -m pytest -q
```

The 24 cases are a self-consistency and regression suite, not paper evidence.
Paper experiments must use naturally generated plans, independently annotated
violations, multiple planner models, and the baselines defined in
`docs/实验与实现说明_v0.1.md`.

## Inherited BrainAgent baseline

An independent implementation of **BrainAgent: A Large Language Model-Driven Multi-Agent Framework for Autonomous Brain
Signal Understanding**. It reproduces the disclosed hierarchy, all 20 named tools, the two-stage RAG design, a reconstructed
60-task benchmark, the 6+4 subject protocol, and the paper's TCR/R-ACC/TCE/latency reporting.

The authors have not released their code or complete 60-task supplementary JSON. This project labels reconstructed tasks and
transparent signal-processing thresholds explicitly; it does not present them as unpublished author artifacts.

## What is implemented

- Tool-free Supervisor with validated JSON routing and final synthesis
- Context-isolated SleepAgent and EmotionAgent with complete-plan execution
- Per-run shared EEG state, tool access control, error/replan handling, JSONL traces, and artifacts
- Six shared tools, nine sleep tools, and five emotion tools (the complete paper tool inventory)
- Shared/sleep/emotion RAG with MiniLM+FAISS retrieval and Cross-Encoder reranking
- Python API, one-shot CLI, interactive CLI, index builder, 60-task resumable benchmark, and output-quality evaluation

All clinical-looking output is explicitly research-use only.

## Setup on the V100 server

```bash
cd /home/quanyj/LIUDEMEI/projects/EEG/EEG-Cabinet
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python scripts/bootstrap_assets.py
/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python -m brainagent index
```

Set the live API key only in the environment:

```bash
export DASHSCOPE_API_KEY='...'
```

Alternatively, put `BRAINAGENT_API_KEY`, `BRAINAGENT_BASE_URL`,
`BRAINAGENT_SUPERVISOR_MODEL`, and `BRAINAGENT_SUBAGENT_MODEL` in the project-root
`.env` file. The file is loaded automatically and is excluded from Git.

Optional overrides are `DASHSCOPE_BASE_URL`, `BRAINAGENT_SUPERVISOR_MODEL`, and
`BRAINAGENT_SUBAGENT_MODEL`.

## Python API

```python
from brainagent import BrainAgent

agent = BrainAgent.from_config("config/default.yaml")
result = agent.run(
    query="Load the EEG and draw the sleep hypnogram.",
    eeg_path="/path/to/SC4001E0-PSG.edf",
    annotation_path="/path/to/SC4001EC-Hypnogram.edf",
)
print(result["response"])
```

## CLI

```bash
python -m brainagent run --eeg /path/to/file.edf --annotation /path/to/labels.edf --query "..."
python -m brainagent chat --eeg /path/to/file.edf --annotation /path/to/labels.edf
python -m brainagent benchmark --eeg /path/to/file.edf --annotation /path/to/labels.edf --mock
python scripts/download_paper_data.py --root /path/to/brainagent-paper-data
python -m brainagent reproduce \
  --data-root /path/to/brainagent-paper-data \
  --output results/deepseek_reproduction \
  --experiments v4-flash early
python -m brainagent output-quality \
  --data-root /path/to/brainagent-paper-data \
  --output results/deepseek_output_quality
pytest
```

Without `DASHSCOPE_API_KEY`, the benchmark automatically uses the deterministic offline mock planner. Normal `run` and
`chat` require either a live API key or the explicit `--mock` flag.

`reproduce` also accepts exact `--task-ids` and `--subject-ids` filters for controlled comparisons. Output-quality evaluation
uses whole-recording signal processing so its numerical fields are compared against an independent exact reference rather
than the runtime sampling shortcut.

See [REPRODUCTION.md](REPRODUCTION.md) for model labels, benchmark definitions, resumability, paper-reference metrics, and
result files.

## Qwen3-8B reliability experiment

The formal EEG-Cabinet experiment uses one FP16 `Qwen/Qwen3-8B` replica per
V100, five paired governance methods, and exactly 1,000 instances per method.
It is resumable by `(method, model_revision, task_id, subject_id, seed)` and
records raw model output, candidate and final plans, state snapshots,
violations, repairs, tool traces, token counts, latency, seeds, and revision.

See [docs/Qwen3-8B_1000实验运行说明.md](docs/Qwen3-8B_1000实验运行说明.md)
for the frozen protocol and launcher.

The formal experiment commands also support an optional OpenAI-compatible
vLLM backend. See [docs/vllm_backend.md](docs/vllm_backend.md) for the server
command, smoke-test example, and result-isolation requirements.
