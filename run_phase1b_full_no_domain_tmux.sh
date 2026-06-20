#!/usr/bin/env bash
set -euo pipefail

# Phase1B full no-domain baseline.
# Uses the completed full SSL checkpoint and the same validation-selection policy
# as the full GRL run. This script does not use test for checkpoint selection.

export PYTHONUNBUFFERED=1

FULL_CACHE_MANIFEST="${FULL_CACHE_MANIFEST:-phase1_cache/phase1b_full_cache_manifest.csv}"
SSL_WEIGHTS="${SSL_WEIGHTS:-phase1_runs/phase1b_full/ssl/sleepnet_ssl_best}"
RUN_DIR="${RUN_DIR:-phase1_runs/phase1b_full/no_domain_baseline_20epoch}"
TRANSFER_DIR="${TRANSFER_DIR:-${RUN_DIR}/transfer}"

TRANSFER_EPOCHS="${TRANSFER_EPOCHS:-20}"
TRANSFER_STEPS_PER_EPOCH="${TRANSFER_STEPS_PER_EPOCH:-400}"
TRANSFER_VAL_STEPS="${TRANSFER_VAL_STEPS:-100}"
RADAR_VIEWS="${RADAR_VIEWS:-16}"
SEED="${SEED:-42}"
POST_EVAL_ONLY="${POST_EVAL_ONLY:-0}"
RUN_TEST="${RUN_TEST:-1}"
FORCE_EVAL="${FORCE_EVAL:-0}"

export FULL_CACHE_MANIFEST RUN_DIR TRANSFER_DIR RADAR_VIEWS SEED RUN_TEST

mkdir -p "${RUN_DIR}" "${TRANSFER_DIR}"

echo "===== Phase1B full no-domain baseline ====="
echo "date=$(date '+%Y-%m-%d %H:%M:%S')"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "FULL_CACHE_MANIFEST=${FULL_CACHE_MANIFEST}"
echo "SSL_WEIGHTS=${SSL_WEIGHTS}"
echo "RUN_DIR=${RUN_DIR}"
echo "TRANSFER_DIR=${TRANSFER_DIR}"
echo "TRANSFER_EPOCHS=${TRANSFER_EPOCHS}"
echo "TRANSFER_STEPS_PER_EPOCH=${TRANSFER_STEPS_PER_EPOCH}"
echo "TRANSFER_VAL_STEPS=${TRANSFER_VAL_STEPS}"
echo "RADAR_VIEWS=${RADAR_VIEWS}"
echo "SEED=${SEED}"
echo "POST_EVAL_ONLY=${POST_EVAL_ONLY}"
echo "RUN_TEST=${RUN_TEST}"
echo "FORCE_EVAL=${FORCE_EVAL}"

if [[ ! -f "${FULL_CACHE_MANIFEST}" ]]; then
  echo "Missing full cache manifest: ${FULL_CACHE_MANIFEST}" >&2
  exit 1
fi

if [[ ! -f "${SSL_WEIGHTS}.index" ]]; then
  echo "Missing SSL weights: ${SSL_WEIGHTS}.index" >&2
  exit 1
fi

if [[ "${POST_EVAL_ONLY}" != "1" ]]; then
  if [[ -f "${RUN_DIR}/train_log.csv" ]]; then
    echo "Refusing to overwrite existing transfer log: ${RUN_DIR}/train_log.csv" >&2
    echo "Use POST_EVAL_ONLY=1 to evaluate the existing run, or set RUN_DIR to a new path." >&2
    exit 1
  fi

  echo "Running full no-domain transfer"
  python -m phase1.transfer_train \
    --cache-manifest "${FULL_CACHE_MANIFEST}" \
    --init-weights "${SSL_WEIGHTS}" \
    --output-dir "${TRANSFER_DIR}" \
    --mode radar \
    --batch-size 1 \
    --epochs "${TRANSFER_EPOCHS}" \
    --steps-per-epoch "${TRANSFER_STEPS_PER_EPOCH}" \
    --val-steps "${TRANSFER_VAL_STEPS}" \
    --lr 1e-5 \
    --ahi-weight 0.0 \
    --domain-weight 0.0 \
    --clipnorm 1.0 \
    --seed "${SEED}" \
    --save-top-k 3 \
    --snapshot-every-epochs 5 \
    --log-csv "${RUN_DIR}/train_log.csv" \
    2>&1 | tee "${RUN_DIR}/transfer_train.log"

  echo "Checking transfer finite status"
  python - <<'PY'
import csv
import math
import os
from pathlib import Path

run_dir = Path(os.environ["RUN_DIR"])
rows = list(csv.DictReader((run_dir / "train_log.csv").open()))
if not rows:
    raise SystemExit("empty train_log.csv")

def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan

nan_sum = sum(int(as_float(row.get("nan_or_inf")) or 0) for row in rows)
if nan_sum != 0:
    raise SystemExit(f"non-finite rows found: {nan_sum}")

best = min(rows, key=lambda row: as_float(row["val_loss"]))
last = rows[-1]
print(
    "best_val_epoch="
    f"{best['epoch']} best_val_loss={best['val_loss']} "
    f"last_epoch={last['epoch']} last_val_loss={last['val_loss']}"
)
PY
else
  echo "POST_EVAL_ONLY=1, skipping transfer training."
fi

echo "Running/resuming validation top-k and frozen test post-eval"
RUN_DIR="${RUN_DIR}" \
FULL_CACHE_MANIFEST="${FULL_CACHE_MANIFEST}" \
RADAR_VIEWS="${RADAR_VIEWS}" \
RUN_TEST="${RUN_TEST}" \
FORCE="${FORCE_EVAL}" \
POST_EVAL_LOG="${RUN_DIR}/post_eval_manual.log" \
bash run_phase1b_full_post_eval.sh

echo "date=$(date '+%Y-%m-%d %H:%M:%S')"
echo "No-domain baseline script finished."
