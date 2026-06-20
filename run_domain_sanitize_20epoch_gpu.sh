#!/usr/bin/env bash
set -euo pipefail

cd /mnt/data4/wz/ResSleepNet

source /home/wz/miniconda3/etc/profile.d/conda.sh
conda activate ressleepnet

export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=/home/wz/miniconda3/envs/ressleepnet/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1

RUN_DIR="phase1_runs/phase1b_medium/domain_sanitize_20epoch"
rm -rf "${RUN_DIR}"
mkdir -p "${RUN_DIR}/transfer"

echo "===== ENV CHECK ====="
echo "which python: $(which python)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
python - <<'PY'
import os
import tensorflow as tf

print("TensorFlow:", tf.__version__)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))

gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)

if not gpus:
    raise SystemExit("ERROR: No GPU visible to TensorFlow. Stop before training.")
PY

echo "===== START TRAINING ====="

/home/wz/miniconda3/envs/ressleepnet/bin/python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_medium_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_medium/ssl/sleepnet_ssl_best \
  --output-dir "${RUN_DIR}/transfer" \
  --mode radar \
  --batch-size 1 \
  --epochs 20 \
  --steps-per-epoch 200 \
  --val-steps 100 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.00001 \
  --domain-prob-clip-epsilon 0.0001 \
  --domain-sanitize-nonfinite-probs \
  --clipnorm 1.0 \
  --seed 42 \
  --save-top-k 3 \
  --snapshot-every-epochs 5 \
  --log-csv "${RUN_DIR}/train_log.csv" \
  2>&1 | tee "${RUN_DIR}/transfer_train.log"
