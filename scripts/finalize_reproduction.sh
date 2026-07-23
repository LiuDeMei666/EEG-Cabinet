#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT=/home/quanyj/LIUDEMEI/projects/EEG/BrainAgent
PYTHON_BIN=/home/quanyj/huguoqiang/anaconda3/envs/EEG_M/bin/python
DATA_ROOT=/home/quanyj/LIUDEMEI/data/raw/brainagent-paper
FULL_DIR=results/deepseek_full_reproduction_v2
COMPARISON_DIR=results/deepseek_subagent_comparison
QUALITY_DIR=results/deepseek_output_quality_exact
FINAL_DIR=results/final
LOG_FILE=results/finalization.log

cd "$PROJECT_ROOT" || exit 1
mkdir -p "$FINAL_DIR"
rm -f "$FINAL_DIR/FINALIZED" "$FINAL_DIR/INCOMPLETE"

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" >> "$LOG_FILE"
}

wait_for_pattern() {
  local pattern=$1
  while pgrep -f "$pattern" >/dev/null 2>&1; do
    log "waiting for: $pattern"
    sleep 60
  done
}

count_latest() {
  local path=$1
  "$PYTHON_BIN" - "$path" <<'PY'
import json
import sys
from pathlib import Path

latest = {}
path = Path(sys.argv[1])
if path.exists():
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        key = (
            item.get("experiment"),
            item.get("case_id"),
            item.get("subject_id"),
            item.get("repeat"),
        )
        latest[key] = item
print(sum(item.get("status") == "ok" for item in latest.values()))
PY
}

log "finalizer started"
wait_for_pattern "brainagent reproduce.*--output $FULL_DIR"
wait_for_pattern "brainagent reproduce.*--output $COMPARISON_DIR"
wait_for_pattern "brainagent output-quality.*--output $QUALITY_DIR"
wait_for_pattern "download_paper_data.py.*--dataset hmc"

for attempt in 1 2 3; do
  log "refresh full metrics attempt $attempt"
  "$PYTHON_BIN" -m brainagent reproduce \
    --suite benchmarks/brainagent_60_tasks.json \
    --subjects benchmarks/paper_subjects.json \
    --data-root "$DATA_ROOT" \
    --output "$FULL_DIR" \
    --experiments v4-flash \
    --repeats 5 \
    --workers 4 >> "$LOG_FILE" 2>&1
  full_count=$(count_latest "$FULL_DIR/records.jsonl")
  log "full status-ok records: $full_count/3000"
  if [ "$full_count" -eq 3000 ]; then
    break
  fi
done

log "refresh comparison metrics"
"$PYTHON_BIN" -m brainagent reproduce \
  --suite benchmarks/smoke_3_levels.json \
  --subjects benchmarks/paper_subjects.json \
  --data-root "$DATA_ROOT" \
  --output "$COMPARISON_DIR" \
  --experiments v4-flash early \
  --repeats 5 \
  --workers 3 \
  --subject-ids ISRUC-I001 >> "$LOG_FILE" 2>&1

for attempt in 1 2 3; do
  log "refresh output quality attempt $attempt"
  "$PYTHON_BIN" -m brainagent output-quality \
    --data-root "$DATA_ROOT" \
    --output "$QUALITY_DIR" >> "$LOG_FILE" 2>&1
  quality_count=$(
    "$PYTHON_BIN" - "$QUALITY_DIR/records.jsonl" <<'PY'
import json
import sys
from pathlib import Path

latest = {}
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if line.strip():
        item = json.loads(line)
        latest[(item["subject_id"], item["case"])] = item
print(sum(item.get("status") == "ok" for item in latest.values()))
PY
  )
  log "quality status-ok records: $quality_count/45"
  if [ "$quality_count" -eq 45 ]; then
    break
  fi
done

log "generate consolidated report"
"$PYTHON_BIN" scripts/generate_final_report.py \
  --full "$FULL_DIR" \
  --comparison "$COMPARISON_DIR" \
  --quality "$QUALITY_DIR" \
  --output "$FINAL_DIR/BrainAgent_DeepSeek_reproduction_report.md" \
  >> "$LOG_FILE" 2>&1

log "run final test suite"
"$PYTHON_BIN" -m pytest -q > "$FINAL_DIR/final_tests.log" 2>&1
test_status=$?

full_count=$(count_latest "$FULL_DIR/records.jsonl")
comparison_count=$(count_latest "$COMPARISON_DIR/records.jsonl")
if [ "$full_count" -eq 3000 ] &&
   [ "$comparison_count" -eq 30 ] &&
   [ "${quality_count:-0}" -eq 45 ] &&
   [ "$test_status" -eq 0 ]; then
  printf '%s\n' "complete" > "$FINAL_DIR/FINALIZED"
  log "finalization complete"
  exit 0
fi

printf '%s\n' "incomplete" > "$FINAL_DIR/INCOMPLETE"
log "finalization incomplete: full=$full_count comparison=$comparison_count quality=${quality_count:-0} tests=$test_status"
exit 1
