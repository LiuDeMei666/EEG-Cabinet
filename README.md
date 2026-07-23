# BrainAgent MVP

An independent, paper-informed implementation of **BrainAgent: A Large Language Model-Driven Multi-Agent Framework for
Autonomous Brain Signal Understanding**. It reproduces the disclosed hierarchy and representative workflows; it does not
claim to reproduce unpublished author code, weights, thresholds, or reported numerical results.

## What is implemented

- Tool-free Supervisor with validated JSON routing and final synthesis
- Context-isolated SleepAgent and EmotionAgent with complete-plan execution
- Per-run shared EEG state, tool access control, error/replan handling, JSONL traces, and artifacts
- Five shared tools, four sleep tools, and two emotion tools used by paper Figures 3-8
- Shared/sleep/emotion RAG with MiniLM+FAISS retrieval and Cross-Encoder reranking
- Python API, one-shot CLI, interactive CLI, index builder, and paper-example benchmark

All clinical-looking output is explicitly research-use only.

## Setup on the V100 server

```bash
cd /home/quanyj/LIUDEMEI/projects/EEG/BrainAgent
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
pytest
```

Without `DASHSCOPE_API_KEY`, the benchmark automatically uses the deterministic offline mock planner. Normal `run` and
`chat` require either a live API key or the explicit `--mock` flag.
