#!/usr/bin/env bash
set -euo pipefail

# Resume or rerun Phase1B full GRL post-evaluation only.
# This script does not train and does not select checkpoints from the test split.

RUN_DIR="${RUN_DIR:-phase1_runs/phase1b_full/grl_w1e4_float32}"
FULL_CACHE_MANIFEST="${FULL_CACHE_MANIFEST:-phase1_cache/phase1b_full_cache_manifest.csv}"
RADAR_VIEWS="${RADAR_VIEWS:-16}"
RUN_TEST="${RUN_TEST:-1}"
FORCE="${FORCE:-0}"
POST_EVAL_LOG="${POST_EVAL_LOG:-${RUN_DIR}/post_eval_manual.log}"

export RUN_DIR FULL_CACHE_MANIFEST RADAR_VIEWS RUN_TEST FORCE

mkdir -p "${RUN_DIR}"
touch "${POST_EVAL_LOG}"
exec > >(tee -a "${POST_EVAL_LOG}") 2>&1

echo "===== Phase1B full post-eval ====="
echo "date=$(date '+%Y-%m-%d %H:%M:%S')"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "RUN_DIR=${RUN_DIR}"
echo "FULL_CACHE_MANIFEST=${FULL_CACHE_MANIFEST}"
echo "RADAR_VIEWS=${RADAR_VIEWS}"
echo "RUN_TEST=${RUN_TEST}"
echo "FORCE=${FORCE}"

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
run_test = os.environ.get("RUN_TEST", "1") == "1"
force = os.environ.get("FORCE", "0") == "1"
top_csv = run_dir / "transfer" / "top_checkpoints.csv"

required_val_keys = [
    "radar_sleep_accuracy",
    "radar_sleep_macro_f1",
    "radar_sleep_kappa",
    "radar_ahi_mae",
    "radar_ahi_rmse",
    "radar_ahi_corr",
    "mean_prediction_probability_std",
]

required_test_keys = required_val_keys + [
    "split",
    "n_nights",
    "radar_views",
    "mean_breath_rate_abs_error_bpm",
]


def load_complete_json(path, required_keys):
    if not path.exists() or force:
        return None
    try:
        data = json.load(path.open())
    except Exception:
        return None
    if all(key in data for key in required_keys):
        return data
    return None


def run_evaluate(weights, split, out_json, log_path):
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
        split,
    ]
    print(f"[RUN] split={split} weights={weights}")
    print(f"[LOG] {log_path}")
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    data = json.load(out_json.open())
    print(
        "[DONE] "
        f"split={split} out={out_json} "
        f"acc={data.get('radar_sleep_accuracy')} "
        f"f1={data.get('radar_sleep_macro_f1')} "
        f"kappa={data.get('radar_sleep_kappa')} "
        f"ahi_mae={data.get('radar_ahi_mae')}"
    )
    return data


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
    metrics = load_complete_json(out_json, required_val_keys)
    if metrics is None:
        metrics = run_evaluate(weights, "val", out_json, log_path)
    else:
        print(f"[SKIP] complete val JSON exists: {out_json}")
    eval_rows.append(
        {
            "rank": rank,
            "epoch": epoch,
            "checkpoint_prefix": weights,
            "val_loss": float(row["val_loss"]),
            "eval_json": str(out_json),
            "radar_sleep_accuracy": float(metrics["radar_sleep_accuracy"]),
            "radar_sleep_macro_f1": float(metrics["radar_sleep_macro_f1"]),
            "radar_sleep_kappa": float(metrics["radar_sleep_kappa"]),
            "radar_ahi_mae": float(metrics["radar_ahi_mae"]),
            "radar_ahi_rmse": float(metrics["radar_ahi_rmse"]),
            "radar_ahi_corr": float(metrics["radar_ahi_corr"]),
            "mean_prediction_probability_std": float(
                metrics["mean_prediction_probability_std"]
            ),
        }
    )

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
    "selection_policy": (
        "validation composite: macro_f1 desc, kappa desc, ahi_mae asc, val_loss asc"
    ),
    "selected": selected,
    "candidates": eval_rows,
}
selection_path = run_dir / "validation_composite_selection.json"
selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
print(f"[WRITE] {selection_path}")
print(json.dumps(selection, indent=2))

if not run_test:
    print("[STOP] RUN_TEST=0, skip frozen test evaluation.")
    raise SystemExit(0)

test_json = run_dir / "eval_report.json"
test_log = run_dir / "evaluate_test_frozen.log"
test_metrics = load_complete_json(test_json, required_test_keys)
if test_metrics is None:
    test_metrics = run_evaluate(
        selected["checkpoint_prefix"],
        "test",
        test_json,
        test_log,
    )
else:
    print(f"[SKIP] complete frozen test JSON exists: {test_json}")

print("[FINAL]")
for key in [
    "split",
    "n_nights",
    "radar_views",
    "radar_sleep_accuracy",
    "radar_sleep_macro_f1",
    "radar_sleep_kappa",
    "radar_ahi_mae",
    "radar_ahi_rmse",
    "radar_ahi_corr",
    "mean_prediction_probability_std",
    "mean_breath_rate_abs_error_bpm",
]:
    print(f"{key}: {test_metrics.get(key)}")
PY

echo "date=$(date '+%Y-%m-%d %H:%M:%S')"
echo "Post-eval finished."
