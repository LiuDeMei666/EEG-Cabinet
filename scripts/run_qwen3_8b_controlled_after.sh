#!/usr/bin/env bash
set -euo pipefail

MAIN_PID="${1:?launcher PID is required}"
PROJECT_ROOT="/home/quanyj/LIUDEMEI/projects/EEG/EEG-Cabinet"
PYTHON="/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python"
MAIN_OUTPUT="$PROJECT_ROOT/results/qwen3_8b_1000"
OUTPUT="$PROJECT_ROOT/results/qwen3_8b_controlled"
REVISION="b968826d9c46dd6066d109eabc6255188de91218"

cd "$PROJECT_ROOT"

while kill -0 "$MAIN_PID" 2>/dev/null; do
  sleep 60
done

"$PYTHON" -c '
import json
from pathlib import Path
report = Path("results/qwen3_8b_1000/statistical-report.json")
if not report.exists() or not json.loads(report.read_text())["complete"]:
    raise SystemExit("Full end-to-end experiment did not complete; controlled run will not start.")
'

mkdir -p "$OUTPUT/logs"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m brainagent controlled-plan-experiment \
  --output "$OUTPUT" \
  --revision "$REVISION" \
  --device cuda:0 \
  --shard-index 0 \
  --num-shards 2 \
  >"$OUTPUT/logs/gpu0.log" 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -m brainagent controlled-plan-experiment \
  --output "$OUTPUT" \
  --revision "$REVISION" \
  --device cuda:0 \
  --shard-index 1 \
  --num-shards 2 \
  >"$OUTPUT/logs/gpu1.log" 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"

"$PYTHON" -m brainagent controlled-plan-experiment \
  --output "$OUTPUT" \
  --merge
