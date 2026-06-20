# Phase 1: SHHS Respiratory Belt to Pseudo-mmWave Transfer

This package implements the first-stage plan without changing the original
`test.py` demo path. The ResSleepNet input contract stays `[1200*1024, 1]`.

## Pipeline

1. Build an SHHS manifest:

```bash
python -m phase1.shhs_manifest --data-root data --output phase1_cache/manifest.csv
```

2. Preprocess EDF respiratory channels into cached full-night arrays:

```bash
python -m phase1.preprocess \
  --manifest phase1_cache/manifest.csv \
  --output-dir phase1_cache/clean \
  --output-manifest phase1_cache/cache_manifest.csv
```

3. Run paired belt/pseudo-radar self-supervised pretraining:

```bash
python -m phase1.ssl_chunk_pretrain \
  --cache-manifest phase1_cache/cache_manifest.csv \
  --init-weights pretrained_model/best_model/best_model \
  --output-dir phase1_runs/ssl_chunk_pretrain \
  --batch-size 8 \
  --chunk-epochs 16
```

4. Run supervised pseudo-radar transfer:

```bash
python -m phase1.transfer_train \
  --cache-manifest phase1_cache/cache_manifest.csv \
  --init-weights phase1_runs/ssl_chunk_pretrain/sleepnet_ssl_best \
  --output-dir phase1_runs/transfer \
  --mode radar \
  --use-gradient-reversal
```

5. Evaluate with multiple pseudo-radar views per held-out night:

```bash
python -m phase1.evaluate \
  --cache-manifest phase1_cache/cache_manifest.csv \
  --weights phase1_runs/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/eval_report.json
```

## Acceptance Smoke Runs

Run a small end-to-end data acceptance check without overwriting the full
training manifests:

```bash
python -m phase1.acceptance \
  --prepare-smoke-data \
  --manifest phase1_cache/acceptance_manifest.csv \
  --cache-manifest phase1_cache/acceptance_cache_manifest.csv \
  --cache-dir phase1_cache/acceptance_clean \
  --output-json phase1_runs/acceptance_report.json \
  --output-md phase1_runs/acceptance_report.md
```

The acceptance report checks source compilation, SHHS path discovery, manifest
integrity, cache array shapes, label alignment, online pseudo-radar generation,
GPU visibility, `tf.data` batch contracts, optional full-night model output
shapes, and the evaluation-report schema. GPU/model checks are skipped unless
the environment exposes TensorFlow and `--model-forward` is set.

For a strict GPU session, run from a shell/container that can see the NVIDIA
devices:

```bash
CUDA_VISIBLE_DEVICES=1 python -m phase1.acceptance \
  --manifest phase1_cache/acceptance_manifest.csv \
  --cache-manifest phase1_cache/acceptance_cache_manifest.csv \
  --model-forward \
  --require-gpu \
  --require-tf-gpu
```

Minimal training/evaluation smoke runs:

```bash
python -m phase1.ssl_chunk_pretrain \
  --cache-manifest phase1_cache/acceptance_cache_manifest.csv \
  --init-weights pretrained_model/best_model/best_model \
  --output-dir phase1_runs/ssl_chunk_smoke \
  --epochs 1 --steps-per-epoch 1 --val-steps 1 \
  --batch-size 1 --chunk-epochs 16 --chunks-per-night 1

python -m phase1.transfer_train \
  --cache-manifest phase1_cache/acceptance_cache_manifest.csv \
  --init-weights phase1_runs/ssl_chunk_smoke/sleepnet_ssl_best \
  --output-dir phase1_runs/transfer_smoke \
  --mode radar \
  --epochs 1 --steps-per-epoch 1 --val-steps 1 --batch-size 1

python -m phase1.evaluate \
  --cache-manifest phase1_cache/acceptance_cache_manifest.csv \
  --weights phase1_runs/transfer_smoke/sleepnet_transfer_best \
  --output-json phase1_runs/eval_report.json \
  --radar-views 2 --max-nights 1
```

## Notes

- SHHS stages are mapped as `0->Wake`, `1/2->Light`, `3/4->Deep`, `5->REM`.
- The simulator returns a demodulated 1D radar respiratory proxy, not raw I/Q or
  range-Doppler tensors.
- Clean respiratory caches are stored once; pseudo-radar views are sampled online
  during training to improve domain randomization and reduce disk usage.
- The default full-night batch size is 1 for RTX 3090 safety. Increase it only
  after checking memory.
