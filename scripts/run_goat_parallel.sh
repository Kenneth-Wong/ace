#!/usr/bin/env bash
set -euo pipefail

# Simple local multi-process runner for GOATBench dev experiments.
# Edit these variables before running.
CONFIG="eval_goatbench"
NAME="default_qwen35-397b_unseen36_snapshotEvi_taskCue_penaltyV1_hiddenSpace_historyRecall_vfm_36xeps0_parallel"
INSTANCES=12
DATASET="goatbench"
MAX_STEPS=""
LOG_FREQ=""
GPU_LIST=(0 1 2 3)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".env" ]]; then
  set -a
  source ".env"
  set +a
fi

PIDS=()

for INSTANCE in $(seq 0 $((INSTANCES - 1))); do
  GPU_ID="${GPU_LIST[$((INSTANCE % ${#GPU_LIST[@]}))]}"
  ERR_FILE="${ROOT_DIR}/err_${NAME}_${INSTANCE}_of_${INSTANCES}.txt"

  CMD=(
    python scripts/main.py
    --config "$CONFIG"
    --name "$NAME"
    --instances "$INSTANCES"
    --instance "$INSTANCE"
    --dataset "$DATASET"
  )

  if [[ -n "$MAX_STEPS" ]]; then
    CMD+=(-ms "$MAX_STEPS")
  fi
  if [[ -n "$LOG_FREQ" ]]; then
    CMD+=(-lf "$LOG_FREQ")
  fi

  echo "Starting instance ${INSTANCE}/${INSTANCES} on GPU ${GPU_ID}"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "${CMD[@]}" > /dev/null 2> "$ERR_FILE" &
  PIDS+=("$!")
done

FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then
    FAILED=1
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "At least one instance failed. Skip aggregation."
  exit 1
fi

echo "All instances finished. Aggregating results..."
AGG_CMD=(python scripts/aggregate_goat_results.py --name "$NAME")
if [[ -n "${LOG_DIR:-}" ]]; then
  AGG_CMD+=(--log-dir "$LOG_DIR")
fi
"${AGG_CMD[@]}"
