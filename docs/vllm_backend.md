# vLLM Backend

EEG-Cabinet can use either the original in-process Transformers backend or an
OpenAI-compatible vLLM server for the formal reliability experiments.

The default is still:

```bash
--backend transformers
```

Use vLLM only for new smoke tests or new experiment output directories. Do not
append vLLM records into the completed `results/qwen3_8b_1000` directory.

## Start a vLLM Server

The tested V100 reference environment is:

- `vllm==0.8.5+cu121`
- `transformers==4.51.3`
- `numpy==2.2.6`
- `fsspec[http]==2026.6.0`

`transformers` must stay below version 5 for vLLM 0.8.5 because later
versions remove tokenizer attributes that this vLLM release accesses.

Example for one V100:

```bash
VLLM_PYTHON=/home/quanyj/LIUDEMEI/.envs/vllm-v100/bin/python \
QWEN3_MODEL_PATH=/home/quanyj/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/<revision> \
CUDA_VISIBLE_DEVICES=0 bash scripts/start_vllm_qwen3_8b.sh
```

The script serves the model on:

```text
http://127.0.0.1:8001/v1
```

If the server uses a local Hugging Face snapshot, set `QWEN3_MODEL_PATH`:

```bash
VLLM_PYTHON=/path/to/vllm-v100/bin/python \
QWEN3_MODEL_PATH=/path/to/models--Qwen--Qwen3-8B/snapshots/<revision> \
GPU_MEMORY_UTILIZATION=0.80 \
MAX_MODEL_LEN=8192 \
CUDA_VISIBLE_DEVICES=0 bash scripts/start_vllm_qwen3_8b.sh
```

## Run a Small Smoke Test

```bash
brainagent reliability-experiment \
  --backend vllm \
  --vllm-base-url http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-8B \
  --revision <pinned-hf-revision> \
  --output results/vllm_smoke \
  --phase preflight \
  --methods king_only \
  --num-shards 1 \
  --shard-index 0 \
  --stop-after 2
```

For servers that do not support OpenAI JSON response format, add:

```bash
--no-vllm-response-format
```

The vLLM client still applies the same JSON validation and one retry used by
the Transformers backend.

## Run Controlled Plan Benchmark

```bash
brainagent controlled-plan-experiment \
  --backend vllm \
  --vllm-base-url http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-8B \
  --revision <pinned-hf-revision> \
  --output results/vllm_controlled \
  --methods eeg_cabinet \
  --num-shards 1 \
  --shard-index 0
```

## Notes

- `--vllm-model` can be used when the served model name differs from
  `--model`.
- The request includes `chat_template_kwargs.enable_thinking=false` and a
  request seed in `extra_body`; exact determinism depends on the installed
  vLLM version.
- V100 runs vLLM's V0 engine with the XFormers attention backend. The V1
  engine and FlashAttention-2 require newer GPU architectures.
- vLLM mainly helps when several workflows issue requests concurrently or when
  the server avoids repeated model loading. A single sequential worker may only
  see a modest speedup.
