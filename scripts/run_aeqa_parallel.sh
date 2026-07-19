#!/usr/bin/env bash
set -euo pipefail

# Simple local multi-process runner for AEQA dev experiments.
# Edit these variables before running.
CONFIG="eval_aeqa"
NAME="default_qwen3vl-32b_184eps_snapshot4prp_taskCue_hiddenSpace_penaltyV1_vfm_parallel"
INSTANCES=8
DATASET="aeqa"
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

  echo "Starting AEQA instance ${INSTANCE}/${INSTANCES} on GPU ${GPU_ID}"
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
  echo "At least one AEQA instance failed. Skip aggregation."
  exit 1
fi

echo "All AEQA instances finished. Aggregating results..."
AEQA_RUN_NAME="$NAME" python - <<'PY'
import os

from src.PCMEQA_logger import PCMEQALogger

log_dir = os.environ.get("LOG_DIR")
if not log_dir:
    raise RuntimeError("LOG_DIR is not set.")

name = os.environ["AEQA_RUN_NAME"]
run_name = name if name.startswith("AEQA_") else f"AEQA_{name}"
run_dir = os.path.join(log_dir, run_name)
if not os.path.isdir(run_dir):
    raise FileNotFoundError(f"AEQA run directory does not exist: {run_dir}")

logger = PCMEQALogger(
    voxel_size=0.1,
    log_freq=1,
    output_dir=run_dir,
    inner_name="aggregate",
)
logger.aggregate_results()
print(f"Aggregated AEQA results in: {run_dir}")
PY
