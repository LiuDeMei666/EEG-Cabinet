# SiliconFlow Backend

EEG-Cabinet supports SiliconFlow as an OpenAI-compatible remote backend. It is intended primarily for the subagent role, allowing SleepAgent and EmotionAgent to run without reserving local GPU memory. The backend has been tested with Qwen/Qwen3-8B.

## Credentials

Provide the key through the shell environment. Do not place it in a repository file, experiment manifest, or command history.

export SILICONFLOW_API_KEY=...

The default endpoint is https://api.siliconflow.cn/v1.

## Qwen3 Structured Output

Qwen3 thinking is enabled by default by the provider and is expensive for the short JSON plans used by EEG-Cabinet. The client sends enable_thinking=false on every request. It also requests JSON-object output, retains the normal validation and retry path, and records backend, model, revision, token usage, and latency with each experiment record.

## Recommended Hybrid Preflight

Use a strong remote model for the Supervisor and Prime Minister, then use SiliconFlow Qwen3-8B for the child agents:

export NVIDIA_API_KEY=...
export SILICONFLOW_API_KEY=...
/home/quanyj/LIUDEMEI/.envs/vllm-v100/bin/python -m brainagent reliability-experiment \
  --backend siliconflow \
  --model Qwen/Qwen3-8B \
  --supervisor-backend nvidia \
  --supervisor-model openai/gpt-oss-120b \
  --output results/hybrid_gptoss120b_siliconflow_qwen3_8b_preflight \
  --phase preflight \
  --methods king_only eeg_cabinet \
  --num-shards 1 \
  --shard-index 0 \
  --stop-after 2

For an all-SiliconFlow comparison, omit the supervisor options. Always use a new result directory when changing a model, provider, or serving configuration: the combined model revision is part of each record key.

## GPU Implications

The SiliconFlow backend runs inference remotely and consumes no local V100 VRAM. Only EEG preprocessing and ordinary local libraries remain local. It does not require a vLLM service to be running.

## Reproducibility Note

The client derives and records a deterministic request seed, but an API provider does not guarantee bitwise deterministic generation. Record the provider model identifier, output timestamp, request settings, and experiment revision in the paper implementation appendix.
