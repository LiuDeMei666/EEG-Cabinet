#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/quanyj/LIUDEMEI/projects/EEG/EEG-Cabinet"
PYTHON="/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python"
DATA_ROOT="/home/quanyj/LIUDEMEI/data/raw/brainagent-paper"
OUTPUT_ROOT="${1:-$PROJECT_ROOT/results/qwen3_8b_1000}"
LOCK="$PROJECT_ROOT/assets/qwen3_8b.lock.json"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_ROOT/logs"

"$PYTHON" scripts/bootstrap_assets.py
"$PYTHON" scripts/download_qwen3_8b.py --verify-only
"$PYTHON" -m brainagent index
"$PYTHON" -m pytest -q
"$PYTHON" -m brainagent reliability-experiment \
  --output "$OUTPUT_ROOT" \
  --write-manifests

REVISION="$("$PYTHON" -c 'import json; print(json.load(open("assets/qwen3_8b.lock.json"))["revision"])')"

run_pair() {
  local phase="$1"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m brainagent reliability-experiment \
    --data-root "$DATA_ROOT" \
    --output "$OUTPUT_ROOT" \
    --model "Qwen/Qwen3-8B" \
    --revision "$REVISION" \
    --device cuda:0 \
    --phase "$phase" \
    --shard-index 0 \
    --num-shards 2 \
    >"$OUTPUT_ROOT/logs/${phase}-gpu0.log" 2>&1 &
  local pid0=$!
  CUDA_VISIBLE_DEVICES=1 "$PYTHON" -m brainagent reliability-experiment \
    --data-root "$DATA_ROOT" \
    --output "$OUTPUT_ROOT" \
    --model "Qwen/Qwen3-8B" \
    --revision "$REVISION" \
    --device cuda:0 \
    --phase "$phase" \
    --shard-index 1 \
    --num-shards 2 \
    >"$OUTPUT_ROOT/logs/${phase}-gpu1.log" 2>&1 &
  local pid1=$!
  wait "$pid0"
  wait "$pid1"
}

run_pair preflight
"$PYTHON" -m brainagent reliability-experiment \
  --output "$OUTPUT_ROOT" \
  --merge \
  --expected-per-method 20 \
  --bootstrap-iterations 200

run_pair full
"$PYTHON" -m brainagent reliability-experiment \
  --output "$OUTPUT_ROOT" \
  --merge \
  --expected-per-method 1000 \
  --bootstrap-iterations 2000
