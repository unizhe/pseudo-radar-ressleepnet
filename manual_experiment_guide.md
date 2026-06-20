# Phase 1B 手动实验说明书

本说明书用于你后续自己在终端手动运行 Phase 1B 实验。这里所有命令都是“写给人执行”的命令清单；本文档本身不会启动训练。

请按阶段执行，不要跳过 pilot / medium / full 的通过门槛。尤其注意：当前 simulator 刚修复，下一步推荐只重跑 pilot evaluation/visualization，不建议直接进入 medium/full。

## 一、当前项目状态总结

### 1. 已完成的产物

- 已完成 master manifest：
  - `phase1_cache/phase1b_master_manifest.csv`
- 已完成 pilot cache：
  - `phase1_cache/phase1b_pilot_cache_manifest.csv`
  - `phase1_cache/phase1b_pilot_clean/`
- 已完成 SSL：
  - `phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best`
  - `phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_last`
  - `phase1_runs/phase1b_pilot/ssl_log.csv`
- no-domain stabilized transfer baseline 已完成：
  - `phase1_runs/phase1b_pilot/no_domain/`
  - 实际 checkpoint prefix 在：
    - `phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_best`
    - `phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_last`

注意：有些描述会把 no-domain best checkpoint 简写成 `phase1_runs/phase1b_pilot/no_domain/sleepnet_transfer_best`。按当前代码实际保存方式，命令里必须使用 `phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_best`，否则 TensorFlow 找不到 `.index` 和 `.data-00000-of-00001` 文件。

### 2. 不建议继续使用的配置

- 原始 transfer 的 domain/adversarial loss 出现爆炸。
- 不建议继续使用原始 domain/adversarial 配置直接扩大规模。
- 后续若要恢复 domain/adversarial，只先做小权重 sweep：
  - `domain_weight=0.001`
  - `domain_weight=0.01`
  - `domain_weight=0.05`

### 3. simulator 已修复

`phase1/radar_simulator.py` 已做以下修复：

- 加入 `0.10-0.70 Hz` 呼吸带通。
- 收窄 drift / noise / dropout / motion / unwrap / IQ / DC / multipath / range leakage 的随机范围。
- 增加 bounded latent：

```text
tanh(robust_normalize(x) / 3.0)
```

- breath-rate mean error 从 `8.40 bpm` 降到 `2.58 bpm`。
- 非生理主峰 views 从 `189/208` 降到 `0/208`。

这说明 simulator 的呼吸频谱问题基本修复，但仍需要用现有 no-domain checkpoint 重新生成 pilot evaluation 和 figures，确认模型指标没有被新 simulator 拉低。

## 二、环境准备

每次打开新终端，都先执行这一组命令。

```bash
cd /mnt/data4/wz/ResSleepNet
conda activate ressleepnet
export LD_LIBRARY_PATH=/home/wz/miniconda3/envs/ressleepnet/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1
nvidia-smi
python - <<'PY'
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
PY
```

如果 `conda activate ressleepnet` 报错，先执行：

```bash
source /home/wz/miniconda3/etc/profile.d/conda.sh
conda activate ressleepnet
```

检查重点：

- `nvidia-smi` 里 GPU 1 应该是 RTX 3090，并且显存基本空闲。
- Python 检查应打印至少一个 GPU，例如 `PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')`。
- 因为设置了 `CUDA_VISIBLE_DEVICES=1`，TensorFlow 看到的 `GPU:0` 实际对应物理 GPU 1。

## 三、Pilot 阶段手动流程

### A. 不需要重复做的事情

当前下一步不需要重复以下步骤：

- 不要重新生成 master manifest，除非原始 SHHS 数据变了。
- 不要重新生成 pilot cache，除非 preprocessing 或 cache 逻辑变了。
- 不要重跑 SSL，除非 SSL 代码或输入 cache 变了。

说明：

- simulator 是在线生成 pseudo-radar view 的，修复 simulator 后通常不需要重建 clean cache。
- 当前推荐先复用已有 no-domain best checkpoint，只重跑 evaluation/visualization。

### B. 只重跑 patched simulator 的 pilot evaluation/visualization

这是当前最推荐的下一步。

目标：

- 使用已有 no-domain best checkpoint。
- 使用修复后的 simulator。
- 重新生成 `eval_report.json` 和 figures。
- 不重新训练。
- `radar_views=8`。
- 输出到：
  - `phase1_runs/phase1b_pilot/no_domain_after_simfix/`

#### 1. 运行 evaluation

```bash
mkdir -p phase1_runs/phase1b_pilot/no_domain_after_simfix
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_pilot/no_domain_after_simfix/eval_report.json \
  --radar-views 8 \
  --split test \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix/evaluate.log
```

成功后应存在：

```bash
ls -lh phase1_runs/phase1b_pilot/no_domain_after_simfix/eval_report.json
```

#### 2. 生成 8 个 PNG figures 和 summary.md

```bash
python -m phase1.visualize_experiment \
  --eval-report phase1_runs/phase1b_pilot/no_domain_after_simfix/eval_report.json \
  --train-log phase1_runs/phase1b_pilot/no_domain/train_log.csv \
  --ssl-log phase1_runs/phase1b_pilot/ssl_log.csv \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_best \
  --output-dir phase1_runs/phase1b_pilot/no_domain_after_simfix/figures \
  --radar-views 8 \
  --split test \
  --run-kind "pilot visual run - no-domain after simulator fix" \
  --oom-status no \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix/visualize.log
```

成功后应生成：

- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/training_curves.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/ssl_curves.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/confusion_matrix_pseudo_radar.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/clean_vs_radar_metrics.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/ahi_scatter.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/hypnogram_examples.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/radar_multiview_consistency.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/signal_psd_examples.png`
- `phase1_runs/phase1b_pilot/no_domain_after_simfix/figures/summary.md`

检查命令：

```bash
python - <<'PY'
from pathlib import Path
d = Path("phase1_runs/phase1b_pilot/no_domain_after_simfix/figures")
pngs = sorted(d.glob("*.png"))
print("PNG count:", len(pngs))
for p in pngs:
    print(" -", p.name)
print("summary.md exists:", (d / "summary.md").exists())
PY
```

#### 3. 检查 eval_report.json 的关键指标

```bash
python - <<'PY'
import json
from pathlib import Path

p = Path("phase1_runs/phase1b_pilot/no_domain_after_simfix/eval_report.json")
r = json.loads(p.read_text())

keys = [
    "radar_sleep_accuracy",
    "radar_sleep_macro_f1",
    "radar_sleep_kappa",
    "radar_ahi_mae",
    "radar_ahi_rmse",
    "radar_ahi_corr",
    "clean_sleep_accuracy",
    "clean_sleep_macro_f1",
    "clean_sleep_kappa",
    "mean_prediction_probability_std",
    "mean_breath_rate_abs_error_bpm",
]

for k in keys:
    print(f"{k}: {r.get(k)}")
PY
```

重点看：

- pseudo-radar sleep accuracy：`radar_sleep_accuracy`
- pseudo-radar macro-F1：`radar_sleep_macro_f1`
- pseudo-radar kappa：`radar_sleep_kappa`
- AHI MAE/RMSE/corr：`radar_ahi_mae`、`radar_ahi_rmse`、`radar_ahi_corr`
- clean belt accuracy/macro-F1/kappa：`clean_sleep_accuracy`、`clean_sleep_macro_f1`、`clean_sleep_kappa`
- multi-view probability std：`mean_prediction_probability_std`
- breath-rate abs error：`mean_breath_rate_abs_error_bpm`

参考旧 no-domain baseline：

- pseudo-radar accuracy：`0.4699`
- pseudo-radar macro-F1：`0.3690`
- pseudo-radar kappa：`0.1839`
- pseudo-radar AHI MAE：`12.6164`
- multi-view probability std：`0.0674`
- breath-rate abs error：修复前 `8.4832 bpm`

修复后最重要的是 breath-rate abs error 应接近 `2.6 bpm`，并且 pseudo-radar metrics 不应明显低于旧 baseline。

### C. 如果需要重跑 no-domain transfer pilot

只有在 evaluation 显示旧 checkpoint 在 patched simulator 下明显不适配时，才重跑 no-domain transfer。

配置要求：

- 使用已有 SSL best checkpoint：
  - `phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best`
- sleep-only-loss
- `ahi_weight=0.0`
- `domain_weight=0.0`
- 不使用 gradient reversal
- `clipnorm=1.0`
- `lr=1e-5`
- `batch=1`
- `epochs=5`
- `steps_per_epoch=40`
- `val_steps=20`
- GPU 1
- 不覆盖旧结果，输出到：
  - `phase1_runs/phase1b_pilot/no_domain_after_simfix_train/`

训练命令：

```bash
mkdir -p phase1_runs/phase1b_pilot/no_domain_after_simfix_train
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_pilot/no_domain_after_simfix_train/transfer \
  --mode radar \
  --batch-size 1 \
  --epochs 5 \
  --steps-per-epoch 40 \
  --val-steps 20 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.0 \
  --sleep-only-loss \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_pilot/no_domain_after_simfix_train/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix_train/transfer_train.log
```

训练后检查：

```bash
python - <<'PY'
import numpy as np
import pandas as pd
from pathlib import Path

root = Path("phase1_runs/phase1b_pilot/no_domain_after_simfix_train")
log = root / "train_log.csv"
df = pd.read_csv(log)
numeric = df.select_dtypes(include=["number"])
print("epochs in log:", len(df))
print("nan_or_inf sum:", int(df["nan_or_inf"].sum()) if "nan_or_inf" in df else "missing column")
print("numeric values finite:", bool(np.isfinite(numeric.to_numpy()).all()))
print("last row:")
print(df.tail(1).T)

for prefix in ["sleepnet_transfer_best", "sleepnet_transfer_last"]:
    idx = root / "transfer" / f"{prefix}.index"
    data = root / "transfer" / f"{prefix}.data-00000-of-00001"
    print(prefix, "exists:", idx.exists() and data.exists())
PY
```

然后用新 checkpoint 做 evaluation：

```bash
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/no_domain_after_simfix_train/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_pilot/no_domain_after_simfix_train/eval_report.json \
  --radar-views 8 \
  --split test \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix_train/evaluate.log
```

生成新 figures：

```bash
python -m phase1.visualize_experiment \
  --eval-report phase1_runs/phase1b_pilot/no_domain_after_simfix_train/eval_report.json \
  --train-log phase1_runs/phase1b_pilot/no_domain_after_simfix_train/train_log.csv \
  --ssl-log phase1_runs/phase1b_pilot/ssl_log.csv \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/no_domain_after_simfix_train/transfer/sleepnet_transfer_best \
  --output-dir phase1_runs/phase1b_pilot/no_domain_after_simfix_train/figures \
  --radar-views 8 \
  --split test \
  --run-kind "pilot visual run - retrained no-domain after simulator fix" \
  --oom-status no \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix_train/visualize.log
```

### D. Pilot 通过/不通过判断

Pilot 只有同时满足以下条件才算通过：

1. `train_log.csv` 行数符合 `epochs`。
2. `nan_or_inf` 全为 `0`。
3. `train_loss` 和 `val_loss` 都是有限数，不是 `NaN` 或 `Inf`。
4. `sleepnet_transfer_best` 和 `sleepnet_transfer_last` 都存在。
5. breath-rate abs error 低于 `3 bpm`，或至少明显低于修复前的 `8.48 bpm`。
6. pseudo-radar metrics 比修复前不下降，最好提升。
7. `summary.md` 和 8 个 PNG 都存在。
8. 如果 domain/adversarial loss 仍爆炸，不进入 medium/full。

建议检查命令：

```bash
python - <<'PY'
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path("phase1_runs/phase1b_pilot/no_domain_after_simfix")
eval_path = root / "eval_report.json"
fig_dir = root / "figures"
report = json.loads(eval_path.read_text())

print("breath-rate abs error:", report.get("mean_breath_rate_abs_error_bpm"))
print("radar accuracy:", report.get("radar_sleep_accuracy"))
print("radar macro-F1:", report.get("radar_sleep_macro_f1"))
print("radar kappa:", report.get("radar_sleep_kappa"))
print("multi-view probability std:", report.get("mean_prediction_probability_std"))
print("PNG count:", len(list(fig_dir.glob("*.png"))))
print("summary exists:", (fig_dir / "summary.md").exists())

train_log = Path("phase1_runs/phase1b_pilot/no_domain/train_log.csv")
if train_log.exists():
    df = pd.read_csv(train_log)
    numeric = df.select_dtypes(include=["number"])
    print("train epochs:", len(df))
    print("nan_or_inf sum:", int(df["nan_or_inf"].sum()) if "nan_or_inf" in df else "missing")
    print("numeric finite:", bool(np.isfinite(numeric.to_numpy()).all()))
PY
```

不通过时不要扩大规模。先回到 pilot，定位是 simulator、cache、SSL、transfer loss 还是显存问题。

## 五、Domain weight sweep 手动流程

这部分等额度和时间允许后再做。目的不是正式训练，而是确认小 domain adversarial weight 是否稳定。

统一配置：

- 使用已有 SSL best checkpoint：
  - `phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best`
- `epochs=3`
- `steps_per_epoch=40`
- `val_steps=20`
- `batch=1`
- `lr=1e-5`
- `clipnorm=1.0`
- `ahi_weight=0.0`
- 使用 `--use-gradient-reversal`
- 不使用 `--sleep-only-loss`

下面把这些目录作为 run root：

- `phase1_runs/phase1b_pilot/domain_w_0001/`
- `phase1_runs/phase1b_pilot/domain_w_001/`
- `phase1_runs/phase1b_pilot/domain_w_005/`

checkpoint 会按当前代码惯例保存在每个 run root 下的 `transfer/` 子目录。

### 1. domain_weight=0.001

```bash
mkdir -p phase1_runs/phase1b_pilot/domain_w_0001
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_pilot/domain_w_0001/transfer \
  --mode radar \
  --use-gradient-reversal \
  --batch-size 1 \
  --epochs 3 \
  --steps-per-epoch 40 \
  --val-steps 20 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.001 \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_pilot/domain_w_0001/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_pilot/domain_w_0001/transfer_train.log
```

### 2. domain_weight=0.01

```bash
mkdir -p phase1_runs/phase1b_pilot/domain_w_001
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_pilot/domain_w_001/transfer \
  --mode radar \
  --use-gradient-reversal \
  --batch-size 1 \
  --epochs 3 \
  --steps-per-epoch 40 \
  --val-steps 20 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.01 \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_pilot/domain_w_001/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_pilot/domain_w_001/transfer_train.log
```

### 3. domain_weight=0.05

```bash
mkdir -p phase1_runs/phase1b_pilot/domain_w_005
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_pilot/domain_w_005/transfer \
  --mode radar \
  --use-gradient-reversal \
  --batch-size 1 \
  --epochs 3 \
  --steps-per-epoch 40 \
  --val-steps 20 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.05 \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_pilot/domain_w_005/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_pilot/domain_w_005/transfer_train.log
```

### 4. 每个 sweep run 结束后做 evaluation

以 `domain_w_0001` 为例：

```bash
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/domain_w_0001/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_pilot/domain_w_0001/eval_report.json \
  --radar-views 8 \
  --split test \
  2>&1 | tee phase1_runs/phase1b_pilot/domain_w_0001/evaluate.log
```

把 `domain_w_0001` 替换为 `domain_w_001` 和 `domain_w_005`，分别跑一遍。

### 5. 如何比较结果

```bash
python - <<'PY'
import json
from pathlib import Path
import pandas as pd

runs = {
    "no_domain_old": "phase1_runs/phase1b_pilot/no_domain",
    "domain_w_0001": "phase1_runs/phase1b_pilot/domain_w_0001",
    "domain_w_001": "phase1_runs/phase1b_pilot/domain_w_001",
    "domain_w_005": "phase1_runs/phase1b_pilot/domain_w_005",
}

for name, root_s in runs.items():
    root = Path(root_s)
    eval_path = root / "eval_report.json"
    log_path = root / "train_log.csv"
    print("\n==", name, "==")
    if eval_path.exists():
        r = json.loads(eval_path.read_text())
        for k in [
            "radar_sleep_accuracy",
            "radar_sleep_macro_f1",
            "radar_sleep_kappa",
            "radar_ahi_mae",
            "mean_prediction_probability_std",
            "mean_breath_rate_abs_error_bpm",
        ]:
            print(k, r.get(k))
    else:
        print("missing eval_report.json")

    if log_path.exists():
        df = pd.read_csv(log_path)
        print("epochs:", len(df))
        print("nan_or_inf sum:", int(df["nan_or_inf"].sum()) if "nan_or_inf" in df else "missing")
        print("last val_loss:", df["val_loss"].iloc[-1] if "val_loss" in df else "missing")
        print("last val_domain_loss:", df["val_domain_loss"].iloc[-1] if "val_domain_loss" in df else "missing")
    else:
        print("missing train_log.csv")
PY
```

### 6. 如何判定某个 domain_weight 稳定

某个 `domain_weight` 只有满足以下条件，才算稳定：

- 3 个 epoch 全部完成。
- `nan_or_inf` 全为 `0`。
- `train_loss`、`val_loss`、`val_sleep_loss`、`val_domain_loss` 都是有限数。
- `val_loss` 没有指数级增长。
- `val_domain_loss` 没有继续爆炸到极大值。
- best/last checkpoint 都存在。
- patched simulator 下的 breath-rate abs error 仍低于 `3 bpm` 或接近 `2.6 bpm`。
- pseudo-radar metrics 至少不明显差于 no-domain baseline。

如果三个权重都不稳定，就不要把 domain/adversarial 带到 medium/full。继续使用 no-domain 作为保守 baseline。

### 7. 出现爆炸时如何停止

如果你在终端看到以下现象，立刻停止当前 run：

- `val_domain_loss` 快速变成几千、几万甚至更高。
- `nan_or_inf=1`。
- `val_loss` 指数级增长。
- 控制台报 `NaN`、`Inf` 或 TensorFlow non-finite error。

前台运行时，按：

```text
Ctrl+C
```

如果用 `nohup` 或后台运行，先找进程：

```bash
ps -ef | grep phase1.transfer_train
```

然后结束对应 PID：

```bash
kill <PID>
```

停止后保留目录和日志，不要删除失败结果。失败日志对判断下一步很重要。

## 六、Medium 阶段手动流程

只有 pilot 满足门槛后才进入 medium。

### 1. medium 数据规模建议

按 `phase1b.md`：

- medium training：`1000` 到 `2000` nights。
- 更推荐 `2000` nights，因为 Phase 1B 文档要求 medium validation 至少约 `200` nights。
- 如果资源紧张，可以先做 `1000` nights，但结论效力会弱一些。

下面命令默认按 `2000` nights 派生：

- train：`1600`
- val：`200`
- test：`200`

### 2. 从 master manifest 派生 medium manifest

```bash
python - <<'PY'
import pandas as pd
from pathlib import Path

master = Path("phase1_cache/phase1b_master_manifest.csv")
out = Path("phase1_cache/phase1b_medium_manifest.csv")
df = pd.read_csv(master)

if "has_required_inputs" in df.columns:
    df = df[df["has_required_inputs"].astype(bool)]

targets = {"train": 1600, "val": 200, "test": 200}
parts = []
for split, n in targets.items():
    part = df[df["split"] == split].head(n)
    print(split, "selected", len(part), "target", n)
    parts.append(part)

medium = pd.concat(parts, ignore_index=True)
out.parent.mkdir(parents=True, exist_ok=True)
medium.to_csv(out, index=False)
print("wrote", len(medium), "rows to", out)
print(medium["split"].value_counts().to_string())
PY
```

如果某个 split 数量不足，不要继续 medium。先检查 master manifest 和 SHHS 原始数据是否完整。

### 3. 生成 medium cache

如果 `phase1_cache/phase1b_medium_cache_manifest.csv` 和 `phase1_cache/phase1b_medium_clean/` 已经存在，并且 preprocessing 逻辑没变，可以不重跑。

如果还没有 medium cache，执行：

```bash
python -m phase1.preprocess \
  --manifest phase1_cache/phase1b_medium_manifest.csv \
  --output-dir phase1_cache/phase1b_medium_clean \
  --output-manifest phase1_cache/phase1b_medium_cache_manifest.csv \
  2>&1 | tee phase1_cache/phase1b_medium_preprocess.log
```

检查 split 和成功数量：

```bash
python - <<'PY'
import pandas as pd
df = pd.read_csv("phase1_cache/phase1b_medium_cache_manifest.csv")
print("rows:", len(df))
print("preprocess_ok:", int(df["preprocess_ok"].sum()))
print(df[df["preprocess_ok"].astype(bool)]["split"].value_counts().to_string())
PY
```

### 4. medium 是否需要重跑 SSL

推荐：正式 medium 需要重跑 SSL。

原因：

- pilot SSL 只看过 300 nights。
- medium 是第一次判断 pseudo-radar transfer 是否有效，应该让 SSL 使用 medium cache。
- 只有做快速 sanity check 时，才临时复用 pilot SSL。

medium SSL 命令：

```bash
mkdir -p phase1_runs/phase1b_medium/ssl
PYTHONUNBUFFERED=1 python -m phase1.ssl_chunk_pretrain \
  --cache-manifest phase1_cache/phase1b_medium_cache_manifest.csv \
  --init-weights pretrained_model/best_model/best_model \
  --output-dir phase1_runs/phase1b_medium/ssl \
  --batch-size 8 \
  --chunk-epochs 16 \
  --chunks-per-night 8 \
  --epochs 30 \
  --steps-per-epoch 200 \
  --val-steps 50 \
  --lr 1e-5 \
  --log-csv phase1_runs/phase1b_medium/ssl_log.csv \
  2>&1 | tee phase1_runs/phase1b_medium/ssl_train.log
```

### 5. medium transfer 推荐配置

优先选择：

- no-domain 保守 baseline；或
- pilot domain sweep 中最稳定的 `domain_weight`。

如果 domain sweep 没有明确稳定结果，先用 no-domain。

medium no-domain transfer 命令：

```bash
mkdir -p phase1_runs/phase1b_medium/no_domain
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_medium_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_medium/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_medium/no_domain/transfer \
  --mode radar \
  --batch-size 1 \
  --epochs 40 \
  --steps-per-epoch 200 \
  --val-steps 100 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.0 \
  --sleep-only-loss \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_medium/no_domain/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_medium/no_domain/transfer_train.log
```

如果 pilot sweep 证明 `domain_weight=0.001` 稳定，则把上面命令中的三行：

```bash
  --ahi-weight 0.0 \
  --domain-weight 0.0 \
  --sleep-only-loss \
```

替换为：

```bash
  --use-gradient-reversal \
  --ahi-weight 0.0 \
  --domain-weight 0.001 \
```

### 6. medium evaluation/visualization

```bash
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_medium_cache_manifest.csv \
  --weights phase1_runs/phase1b_medium/no_domain/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_medium/no_domain/eval_report.json \
  --radar-views 8 \
  --split test \
  2>&1 | tee phase1_runs/phase1b_medium/no_domain/evaluate.log
```

```bash
python -m phase1.visualize_experiment \
  --eval-report phase1_runs/phase1b_medium/no_domain/eval_report.json \
  --train-log phase1_runs/phase1b_medium/no_domain/train_log.csv \
  --ssl-log phase1_runs/phase1b_medium/ssl_log.csv \
  --cache-manifest phase1_cache/phase1b_medium_cache_manifest.csv \
  --weights phase1_runs/phase1b_medium/no_domain/transfer/sleepnet_transfer_best \
  --output-dir phase1_runs/phase1b_medium/no_domain/figures \
  --radar-views 8 \
  --split test \
  --run-kind "medium visual run - no-domain" \
  --oom-status no \
  2>&1 | tee phase1_runs/phase1b_medium/no_domain/visualize.log
```

如果 medium 使用的是 domain sweep 配置，把路径里的 `no_domain` 替换为对应 run 名，例如 `domain_w_0001`。

### 7. medium 通过/不通过标准

Medium 通过条件：

- medium cache 成功样本数接近 `2000`，且 train/val/test 都有足够样本。
- SSL 完成 `30` epochs，`nan_or_inf=0`，保存 best/last。
- transfer 完成 `40` epochs，`nan_or_inf=0`，保存 best/last。
- evaluation JSON 存在，关键指标都是有限数。
- `mean_breath_rate_abs_error_bpm <= 3`，或非常接近并能解释。
- `mean_prediction_probability_std <= 0.08`。
- pseudo-radar sleep macro-F1 / kappa 不低于 pilot，最好明显提升。
- clean belt 指标没有严重退化。
- 8 个 PNG 和 `summary.md` 都生成成功。

Medium 不通过时：

- 不进入 full。
- 保留失败目录和日志。
- 回到 pilot，优先检查：
  - simulator 是否仍有频谱异常；
  - domain_weight 是否导致 loss 爆炸；
  - cache split 是否不均衡；
  - SSL 是否欠训练或不稳定；
  - transfer `val_loss` 是否持续上升。

## 七、Full 阶段手动流程

Full 是最后一步，只有 medium 通过后才做。

### 1. full manifest 命令

如果原始 SHHS 数据没有变化，可以从已有 master manifest 派生 full manifest：

```bash
python - <<'PY'
import pandas as pd
from pathlib import Path

master = Path("phase1_cache/phase1b_master_manifest.csv")
out = Path("phase1_cache/phase1b_full_manifest.csv")
df = pd.read_csv(master)

if "has_required_inputs" in df.columns:
    df = df[df["has_required_inputs"].astype(bool)]

out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print("wrote", len(df), "rows to", out)
print(df["split"].value_counts().to_string())
PY
```

如果原始数据变了，才重新生成 master：

```bash
python -m phase1.shhs_manifest \
  --data-root data \
  --output phase1_cache/phase1b_master_manifest.csv \
  --seed 42 \
  2>&1 | tee phase1_cache/phase1b_master_manifest.log
```

### 2. full cache 命令

```bash
python -m phase1.preprocess \
  --manifest phase1_cache/phase1b_full_manifest.csv \
  --output-dir phase1_cache/phase1b_full_clean \
  --output-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  2>&1 | tee phase1_cache/phase1b_full_preprocess.log
```

预计磁盘占用：

- 当前 pilot clean cache：约 `1.1G / 300 nights`。
- full master manifest 约 `8444` 行。
- 粗略估计 full clean cache 可能需要 `30G` 到 `35G`，加上训练产物和日志建议至少预留 `50G` 以上。

实际运行前检查：

```bash
df -h .
du -sh phase1_cache/phase1b_pilot_clean
```

### 3. full SSL 命令

Full SSL 建议从原始 best model 初始化，不要从 pilot/medium SSL 接着训，避免混淆实验记录。

```bash
mkdir -p phase1_runs/phase1b_full/ssl
PYTHONUNBUFFERED=1 python -m phase1.ssl_chunk_pretrain \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --init-weights pretrained_model/best_model/best_model \
  --output-dir phase1_runs/phase1b_full/ssl \
  --batch-size 8 \
  --chunk-epochs 16 \
  --chunks-per-night 8 \
  --epochs 50 \
  --steps-per-epoch 400 \
  --val-steps 100 \
  --lr 1e-5 \
  --log-csv phase1_runs/phase1b_full/ssl_log.csv \
  2>&1 | tee phase1_runs/phase1b_full/ssl_train.log
```

如果 SSL 显存不足，优先按这个顺序降：

1. `--batch-size 8` 降到 `4`。
2. `--chunks-per-night 8` 降到 `4`。
3. `--chunk-epochs 16` 降到 `8`。

### 4. full transfer 命令

下面命令是 no-domain 保守版本。只有当 medium 证明某个 domain_weight 稳定时，才把它替换成 domain/adversarial 版本。

```bash
mkdir -p phase1_runs/phase1b_full/no_domain
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_full/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_full/no_domain/transfer \
  --mode radar \
  --batch-size 1 \
  --epochs 60 \
  --steps-per-epoch 400 \
  --val-steps 100 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.0 \
  --sleep-only-loss \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_full/no_domain/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_full/no_domain/transfer_train.log
```

如果 medium 证明 `domain_weight=0.001` 稳定，可用：

```bash
mkdir -p phase1_runs/phase1b_full/domain_w_0001
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_full/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_full/domain_w_0001/transfer \
  --mode radar \
  --use-gradient-reversal \
  --batch-size 1 \
  --epochs 60 \
  --steps-per-epoch 400 \
  --val-steps 100 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.001 \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_full/domain_w_0001/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_full/domain_w_0001/transfer_train.log
```

### 5. full evaluation 命令

Full 最终 evaluation 建议 `radar_views=16`。

```bash
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --weights phase1_runs/phase1b_full/no_domain/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_full/no_domain/eval_report.json \
  --radar-views 16 \
  --split test \
  2>&1 | tee phase1_runs/phase1b_full/no_domain/evaluate.log
```

```bash
python -m phase1.visualize_experiment \
  --eval-report phase1_runs/phase1b_full/no_domain/eval_report.json \
  --train-log phase1_runs/phase1b_full/no_domain/train_log.csv \
  --ssl-log phase1_runs/phase1b_full/ssl_log.csv \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --weights phase1_runs/phase1b_full/no_domain/transfer/sleepnet_transfer_best \
  --output-dir phase1_runs/phase1b_full/no_domain/figures \
  --radar-views 16 \
  --split test \
  --run-kind "full visual run - no-domain" \
  --oom-status no \
  2>&1 | tee phase1_runs/phase1b_full/no_domain/visualize.log
```

如果 full 用的是 domain run，把 `no_domain` 换成对应目录。

### 6. 预计耗时和磁盘提醒

耗时会取决于 GPU 是否独占、磁盘读取速度、cache 数量和 `steps_per_epoch`。

粗略建议：

- pilot evaluation/visualization：通常是分钟级到十几分钟级。
- medium preprocess：可能数小时。
- medium SSL/transfer：可能数小时到一天。
- full preprocess：可能更久，取决于 EDF 读取速度。
- full SSL/transfer：可能按天计算。

正式 full 前务必检查：

```bash
nvidia-smi
df -h .
du -sh phase1_cache phase1_runs
```

### 7. 用 tmux 或 nohup 跑长任务

推荐 tmux，因为可以随时回来查看。

```bash
tmux new -s phase1b_full
```

进入 tmux 后，重新执行环境准备：

```bash
cd /mnt/data4/wz/ResSleepNet
conda activate ressleepnet
export LD_LIBRARY_PATH=/home/wz/miniconda3/envs/ressleepnet/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1
nvidia-smi
```

然后运行训练命令。

离开 tmux 但不中断任务：

```text
Ctrl+b 然后按 d
```

重新进入：

```bash
tmux attach -t phase1b_full
```

如果使用 nohup：

```bash
mkdir -p phase1_runs/phase1b_full/no_domain
nohup python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_full/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_full/no_domain/transfer \
  --mode radar \
  --batch-size 1 \
  --epochs 60 \
  --steps-per-epoch 400 \
  --val-steps 100 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.0 \
  --sleep-only-loss \
  --clipnorm 1.0 \
  --seed 42 \
  --log-csv phase1_runs/phase1b_full/no_domain/train_log.csv \
  > phase1_runs/phase1b_full/no_domain/transfer_nohup.log 2>&1 &
```

### 8. 定期检查 GPU、日志、checkpoint

检查 GPU：

```bash
nvidia-smi
```

看训练日志：

```bash
tail -f phase1_runs/phase1b_full/no_domain/transfer_train.log
```

看 CSV 最新一行：

```bash
python - <<'PY'
import pandas as pd
p = "phase1_runs/phase1b_full/no_domain/train_log.csv"
df = pd.read_csv(p)
print(df.tail(1).T)
PY
```

检查 checkpoint：

```bash
ls -lh phase1_runs/phase1b_full/no_domain/transfer/sleepnet_transfer_best*
ls -lh phase1_runs/phase1b_full/no_domain/transfer/sleepnet_transfer_last*
```

### 9. 如何从 checkpoint 恢复

当前 `phase1.transfer_train` 只保存模型权重，不保存 optimizer 状态，所以不能做到完全精确续训。

可行方式是“从 last checkpoint 重新初始化一个新 run”：

```bash
mkdir -p phase1_runs/phase1b_full/no_domain_resume_01
PYTHONUNBUFFERED=1 python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_full_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_full/no_domain/transfer/sleepnet_transfer_last \
  --output-dir phase1_runs/phase1b_full/no_domain_resume_01/transfer \
  --mode radar \
  --batch-size 1 \
  --epochs 20 \
  --steps-per-epoch 400 \
  --val-steps 100 \
  --lr 1e-5 \
  --ahi-weight 0.0 \
  --domain-weight 0.0 \
  --sleep-only-loss \
  --clipnorm 1.0 \
  --seed 43 \
  --log-csv phase1_runs/phase1b_full/no_domain_resume_01/train_log.csv \
  2>&1 | tee phase1_runs/phase1b_full/no_domain_resume_01/transfer_train.log
```

注意：

- 这是继续使用权重，不是恢复 optimizer。
- 新 run 必须使用新目录，不要覆盖旧 run。

### 10. 如何避免覆盖 pilot/medium 结果

原则：

- 每个实验都用新 run root。
- 不要把新训练写回旧目录。
- 不要复用旧 `train_log.csv`。
- checkpoint 目录也要新建。

推荐命名：

```text
phase1_runs/phase1b_pilot/no_domain_after_simfix/
phase1_runs/phase1b_pilot/no_domain_after_simfix_train/
phase1_runs/phase1b_pilot/domain_w_0001/
phase1_runs/phase1b_medium/no_domain/
phase1_runs/phase1b_medium/domain_w_0001/
phase1_runs/phase1b_full/no_domain/
phase1_runs/phase1b_full/domain_w_0001/
phase1_runs/phase1b_full/no_domain_resume_01/
```

## 我下一步应该手动执行的最小命令清单

### 1. 激活环境和 GPU 检查

```bash
cd /mnt/data4/wz/ResSleepNet
conda activate ressleepnet
export LD_LIBRARY_PATH=/home/wz/miniconda3/envs/ressleepnet/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1
nvidia-smi
python - <<'PY'
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
PY
```

### 2. 用 patched simulator 重跑 pilot evaluation

```bash
mkdir -p phase1_runs/phase1b_pilot/no_domain_after_simfix
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_pilot/no_domain_after_simfix/eval_report.json \
  --radar-views 8 \
  --split test \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix/evaluate.log
```

### 3. 生成 figures 和 summary.md

```bash
python -m phase1.visualize_experiment \
  --eval-report phase1_runs/phase1b_pilot/no_domain_after_simfix/eval_report.json \
  --train-log phase1_runs/phase1b_pilot/no_domain/train_log.csv \
  --ssl-log phase1_runs/phase1b_pilot/ssl_log.csv \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/no_domain/transfer/sleepnet_transfer_best \
  --output-dir phase1_runs/phase1b_pilot/no_domain_after_simfix/figures \
  --radar-views 8 \
  --split test \
  --run-kind "pilot visual run - no-domain after simulator fix" \
  --oom-status no \
  2>&1 | tee phase1_runs/phase1b_pilot/no_domain_after_simfix/visualize.log
```

### 4. 检查 eval_report 和 figures

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("phase1_runs/phase1b_pilot/no_domain_after_simfix")
r = json.loads((root / "eval_report.json").read_text())
fig_dir = root / "figures"

for k in [
    "radar_sleep_accuracy",
    "radar_sleep_macro_f1",
    "radar_sleep_kappa",
    "radar_ahi_mae",
    "radar_ahi_rmse",
    "radar_ahi_corr",
    "clean_sleep_accuracy",
    "clean_sleep_macro_f1",
    "clean_sleep_kappa",
    "mean_prediction_probability_std",
    "mean_breath_rate_abs_error_bpm",
]:
    print(k, r.get(k))

print("PNG count:", len(list(fig_dir.glob("*.png"))))
print("summary.md exists:", (fig_dir / "summary.md").exists())
PY
```

### 5. 根据结果决定下一步

- 如果 breath-rate abs error 低于 `3 bpm`，并且 pseudo-radar metrics 不下降：可以考虑 domain_weight sweep。
- 如果 pseudo-radar metrics 明显下降：先重跑 no-domain transfer pilot。
- 如果 domain/adversarial 继续爆炸：不要进入 medium/full，继续保守 no-domain 或回到 pilot 修配置。
- 只有 pilot 满足门槛后，才进入 medium。
