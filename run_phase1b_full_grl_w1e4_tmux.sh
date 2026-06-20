#!/usr/bin/env bash
set -euo pipefail

# Phase1B full-scale GRL run script.
# Intended for tmux/background use when GPU time is available.
# This script does not use the test split for checkpoint selection.

export PYTHONUNBUFFERED=1

DATA_ROOT="${DATA_ROOT:-data}"
SEED="${SEED:-42}"
RADAR_VIEWS="${RADAR_VIEWS:-16}"

MASTER_MANIFEST="${MASTER_MANIFEST:-phase1_cache/phase1b_master_manifest.csv}"
FULL_MANIFEST="${FULL_MANIFEST:-phase1_cache/phase1b_full_manifest.csv}"
FULL_CACHE_MANIFEST="${FULL_CACHE_MANIFEST:-phase1_cache/phase1b_full_cache_manifest.csv}"
FULL_CLEAN_DIR="${FULL_CLEAN_DIR:-phase1_cache/phase1b_full_clean}"

FULL_ROOT="${FULL_ROOT:-phase1_runs/phase1b_full}"
SSL_DIR="${SSL_DIR:-${FULL_ROOT}/ssl}"
RUN_DIR="${RUN_DIR:-${FULL_ROOT}/grl_w1e4_float32}"
TRANSFER_DIR="${TRANSFER_DIR:-${RUN_DIR}/transfer}"

SSL_EPOCHS="${SSL_EPOCHS:-50}"
SSL_STEPS_PER_EPOCH="${SSL_STEPS_PER_EPOCH:-400}"
SSL_VAL_STEPS="${SSL_VAL_STEPS:-100}"
SSL_BATCH_SIZE="${SSL_BATCH_SIZE:-8}"
CHUNK_EPOCHS="${CHUNK_EPOCHS:-16}"
CHUNKS_PER_NIGHT="${CHUNKS_PER_NIGHT:-8}"

TRANSFER_EPOCHS="${TRANSFER_EPOCHS:-60}"
TRANSFER_STEPS_PER_EPOCH="${TRANSFER_STEPS_PER_EPOCH:-400}"
TRANSFER_VAL_STEPS="${TRANSFER_VAL_STEPS:-100}"
PATIENCE_WARN="${PATIENCE_WARN:-15}"
RUN_VISUALIZE="${RUN_VISUALIZE:-0}"

export DATA_ROOT SEED RADAR_VIEWS
export MASTER_MANIFEST FULL_MANIFEST FULL_CACHE_MANIFEST FULL_CLEAN_DIR
export FULL_ROOT SSL_DIR RUN_DIR TRANSFER_DIR
export SSL_EPOCHS SSL_STEPS_PER_EPOCH SSL_VAL_STEPS SSL_BATCH_SIZE
export CHUNK_EPOCHS CHUNKS_PER_NIGHT
export TRANSFER_EPOCHS TRANSFER_STEPS_PER_EPOCH TRANSFER_VAL_STEPS PATIENCE_WARN
export RUN_VISUALIZE

mkdir -p "${FULL_ROOT}" "${RUN_DIR}"

echo "Phase1B full GRL w1e-4 run"
echo "DATA_ROOT=${DATA_ROOT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "FULL_MANIFEST=${FULL_MANIFEST}"
echo "FULL_CACHE_MANIFEST=${FULL_CACHE_MANIFEST}"
echo "SSL_DIR=${SSL_DIR}"
echo "RUN_DIR=${RUN_DIR}"
echo "TRANSFER_DIR=${TRANSFER_DIR}"
echo "RADAR_VIEWS=${RADAR_VIEWS}"

if [[ ! -f "${MASTER_MANIFEST}" ]]; then
  echo "Master manifest missing; generating ${MASTER_MANIFEST}"
  python -m phase1.shhs_manifest \
    --data-root "${DATA_ROOT}" \
    --output "${MASTER_MANIFEST}" \
    --seed "${SEED}" \
    2>&1 | tee "${FULL_ROOT}/full_master_manifest.log"
fi

if [[ ! -f "${FULL_MANIFEST}" ]]; then
  echo "Deriving full manifest from ${MASTER_MANIFEST}"
  python - <<'PY'
import os
from pathlib import Path
import pandas as pd

master = Path(os.environ.get("MASTER_MANIFEST", "phase1_cache/phase1b_master_manifest.csv"))
out = Path(os.environ.get("FULL_MANIFEST", "phase1_cache/phase1b_full_manifest.csv"))
df = pd.read_csv(master)
if "has_required_inputs" in df.columns:
    df = df[df["has_required_inputs"].astype(bool)]
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows to {out}")
print(df["split"].value_counts(dropna=False).to_string())
PY
else
  echo "Full manifest exists; reusing ${FULL_MANIFEST}"
fi

if [[ ! -f "${FULL_CACHE_MANIFEST}" ]]; then
  echo "Preprocessing full cache"
  python -m phase1.preprocess \
    --manifest "${FULL_MANIFEST}" \
    --output-dir "${FULL_CLEAN_DIR}" \
    --output-manifest "${FULL_CACHE_MANIFEST}" \
    2>&1 | tee "${FULL_ROOT}/full_preprocess.log"
else
  echo "Full cache manifest exists; reusing ${FULL_CACHE_MANIFEST}"
fi

if [[ ! -f "${SSL_DIR}/sleepnet_ssl_best.index" ]]; then
  echo "Running full SSL"
  mkdir -p "${SSL_DIR}"
  python -m phase1.ssl_chunk_pretrain \
    --cache-manifest "${FULL_CACHE_MANIFEST}" \
    --init-weights pretrained_model/best_model/best_model \
    --output-dir "${SSL_DIR}" \
    --batch-size "${SSL_BATCH_SIZE}" \
    --chunk-epochs "${CHUNK_EPOCHS}" \
    --chunks-per-night "${CHUNKS_PER_NIGHT}" \
    --epochs "${SSL_EPOCHS}" \
    --steps-per-epoch "${SSL_STEPS_PER_EPOCH}" \
    --val-steps "${SSL_VAL_STEPS}" \
    --lr 1e-5 \
    --seed "${SEED}" \
    --log-csv "${FULL_ROOT}/ssl_log.csv" \
    2>&1 | tee "${FULL_ROOT}/ssl_train.log"
else
  echo "SSL best exists; reusing ${SSL_DIR}/sleepnet_ssl_best"
fi

if [[ -f "${RUN_DIR}/train_log.csv" ]]; then
  echo "Refusing to overwrite existing transfer log: ${RUN_DIR}/train_log.csv"
  echo "Set RUN_DIR to a new directory or move the existing run before restarting."
  exit 1
fi

echo "Running full transfer with GRL w1e-4, domain_head_float32, no sanitize"
mkdir -p "${TRANSFER_DIR}"
python -m phase1.transfer_train \
  --cache-manifest "${FULL_CACHE_MANIFEST}" \
  --init-weights "${SSL_DIR}/sleepnet_ssl_best" \
  --output-dir "${TRANSFER_DIR}" \
  --mode radar \
  --use-gradient-reversal \
  --batch-size 1 \
  --epochs "${TRANSFER_EPOCHS}" \
  --steps-per-epoch "${TRANSFER_STEPS_PER_EPOCH}" \
  --val-steps "${TRANSFER_VAL_STEPS}" \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 1e-4 \
  --domain-prob-clip-epsilon 0.0001 \
  --domain-head-float32 \
  --clipnorm 1.0 \
  --seed "${SEED}" \
  --save-top-k 3 \
  --snapshot-every-epochs 5 \
  --log-csv "${RUN_DIR}/train_log.csv" \
  2>&1 | tee "${RUN_DIR}/transfer_train.log"

echo "Checking strict finite and sanitize counters"
python - <<'PY'
import csv
import math
import os
from pathlib import Path

log_path = Path(os.environ["RUN_DIR"]) / "train_log.csv"
patience_warn = int(os.environ.get("PATIENCE_WARN", "15"))
rows = list(csv.DictReader(log_path.open()))
if not rows:
    raise SystemExit(f"empty train log: {log_path}")

def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan

nan_sum = sum(int(as_float(r.get("nan_or_inf")) or 0) for r in rows if r.get("nan_or_inf", "") != "")
sanitized = 0.0
for row in rows:
    sanitized += as_float(row.get("train_domain_sanitized_rows")) if math.isfinite(as_float(row.get("train_domain_sanitized_rows"))) else 0.0
    sanitized += as_float(row.get("val_domain_sanitized_rows")) if math.isfinite(as_float(row.get("val_domain_sanitized_rows"))) else 0.0
if nan_sum != 0:
    raise SystemExit(f"non-finite transfer metric rows found: {nan_sum}")
if sanitized != 0:
    raise SystemExit(f"sanitize rows found despite no-sanitize policy: {sanitized}")
finite_rows = [r for r in rows if math.isfinite(as_float(r.get("val_loss")))]
best = min(finite_rows, key=lambda r: as_float(r["val_loss"]))
last_epoch = int(float(rows[-1]["epoch"]))
best_epoch = int(float(best["epoch"]))
print(f"best_val_epoch={best_epoch} best_val_loss={best['val_loss']} last_epoch={last_epoch}")
if last_epoch - best_epoch >= patience_warn:
    print(f"WARNING: no new best for {last_epoch - best_epoch} epochs; exceeds patience warning {patience_warn}.")
PY

echo "Evaluating top-k checkpoints on validation split only"
python - <<'PY'
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

run_dir = Path(os.environ["RUN_DIR"])
cache_manifest = os.environ["FULL_CACHE_MANIFEST"]
radar_views = os.environ.get("RADAR_VIEWS", "16")
top_csv = run_dir / "transfer" / "top_checkpoints.csv"
if not top_csv.exists():
    raise SystemExit(f"missing top checkpoints: {top_csv}")

rows = list(csv.DictReader(top_csv.open()))
if not rows:
    raise SystemExit(f"empty top checkpoints: {top_csv}")

eval_rows = []
for row in rows:
    rank = int(row["rank"])
    epoch = int(float(row["epoch"]))
    weights = row["checkpoint_prefix"]
    out_json = run_dir / f"eval_val_top_rank_{rank}_epoch_{epoch:03d}.json"
    log_path = run_dir / f"eval_val_top_rank_{rank}_epoch_{epoch:03d}.log"
    cmd = [
        sys.executable,
        "-m",
        "phase1.evaluate",
        "--cache-manifest",
        cache_manifest,
        "--weights",
        weights,
        "--output-json",
        str(out_json),
        "--radar-views",
        radar_views,
        "--split",
        "val",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    metrics = json.load(out_json.open())
    eval_rows.append({
        "rank": rank,
        "epoch": epoch,
        "checkpoint_prefix": weights,
        "val_loss": float(row["val_loss"]),
        "eval_json": str(out_json),
        "radar_sleep_macro_f1": float(metrics["radar_sleep_macro_f1"]),
        "radar_sleep_kappa": float(metrics["radar_sleep_kappa"]),
        "radar_ahi_mae": float(metrics["radar_ahi_mae"]),
        "radar_sleep_accuracy": float(metrics["radar_sleep_accuracy"]),
        "mean_prediction_probability_std": float(metrics["mean_prediction_probability_std"]),
    })

# Validation composite: macro-F1 desc, kappa desc, AHI MAE asc, val_loss asc.
selected = sorted(
    eval_rows,
    key=lambda r: (
        -r["radar_sleep_macro_f1"],
        -r["radar_sleep_kappa"],
        r["radar_ahi_mae"],
        r["val_loss"],
    ),
)[0]
selection = {
    "selection_policy": "validation composite: macro_f1 desc, kappa desc, ahi_mae asc, val_loss asc",
    "selected": selected,
    "candidates": eval_rows,
}
out = run_dir / "validation_composite_selection.json"
out.write_text(json.dumps(selection, indent=2), encoding="utf-8")
print(json.dumps(selection, indent=2))
PY

echo "Running frozen test evaluation once for validation-selected checkpoint"
python - <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

run_dir = Path(os.environ["RUN_DIR"])
cache_manifest = os.environ["FULL_CACHE_MANIFEST"]
radar_views = os.environ.get("RADAR_VIEWS", "16")
selection = json.load((run_dir / "validation_composite_selection.json").open())
weights = selection["selected"]["checkpoint_prefix"]
cmd = [
    sys.executable,
    "-m",
    "phase1.evaluate",
    "--cache-manifest",
    cache_manifest,
    "--weights",
    weights,
    "--output-json",
    str(run_dir / "eval_report.json"),
    "--radar-views",
    radar_views,
    "--split",
    "test",
]
with (run_dir / "evaluate_test_frozen.log").open("w", encoding="utf-8") as log:
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
print(f"frozen test eval written to {run_dir / 'eval_report.json'}")
PY

if [[ "${RUN_VISUALIZE}" == "1" ]]; then
  echo "Generating optional final visualization"
  SELECTED_WEIGHTS="$(python - <<'PY'
import json
import os
from pathlib import Path
run_dir = Path(os.environ["RUN_DIR"])
selection = json.load((run_dir / "validation_composite_selection.json").open())
print(selection["selected"]["checkpoint_prefix"])
PY
)"
  python -m phase1.visualize_experiment \
    --eval-report "${RUN_DIR}/eval_report.json" \
    --train-log "${RUN_DIR}/train_log.csv" \
    --ssl-log "${FULL_ROOT}/ssl_log.csv" \
    --cache-manifest "${FULL_CACHE_MANIFEST}" \
    --weights "${SELECTED_WEIGHTS}" \
    --output-dir "${RUN_DIR}/figures" \
    --radar-views "${RADAR_VIEWS}" \
    --split test \
    --run-kind "full visual run - GRL w1e-4 float32" \
    --oom-status no \
    --summary-note "Checkpoint selected by validation composite over top-k; test split was used only once for frozen final evaluation." \
    2>&1 | tee "${RUN_DIR}/visualize.log"
fi

echo "Done. Outputs are under ${RUN_DIR}"
