# Phase1B Full GRL w1e-4 运行说明

用途：在后续 GPU 时间充足时，执行 Phase1B full-scale 验证实验。除非 full-scale 训练实际完成并通过评估，否则不要用它替代当前已经收口的 medium-scale 结论。

## 主配置

full 阶段主配置使用 GRL domain-adversarial 方案：

```text
--use-gradient-reversal
--ahi-weight 0.0
--domain-weight 1e-4
--domain-head-float32
--domain-prob-clip-epsilon 0.0001
--clipnorm 1.0
--save-top-k 3
--snapshot-every-epochs 5
```

不要开启 sanitize。若训练日志中任何 sanitize counter 非零，该 run 应视为失败，需要重新检查。

## 脚本

脚本路径：

```text
run_phase1b_full_grl_w1e4_tmux.sh
```

默认输出：

```text
phase1_cache/phase1b_full_manifest.csv
phase1_cache/phase1b_full_cache_manifest.csv
phase1_cache/phase1b_full_clean/
phase1_runs/phase1b_full/ssl/
phase1_runs/phase1b_full/grl_w1e4_float32/
```

脚本会依次执行：

1. 生成或复用 master manifest。
2. 从 master manifest 派生 full manifest。
3. 生成或复用 full cache。
4. 运行 full SSL。
5. 运行 full GRL transfer。
6. 只在 `val` split 上评估 top-k checkpoints。
7. 使用 validation composite 选择 checkpoint：macro-F1 降序、kappa 降序、AHI MAE 升序、validation loss 升序。
8. 对 validation-selected checkpoint 只运行一次 frozen `test` evaluation。

## tmux 用法

示例：

```bash
cd /mnt/data4/wz/ResSleepNet
tmux new -s phase1b_full_grl
CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_grl_w1e4_tmux.sh
```

从 tmux 中 detach：

```text
Ctrl-b d
```

查看 transfer 训练日志：

```bash
tail -f phase1_runs/phase1b_full/grl_w1e4_float32/transfer_train.log
```

## 资源参数覆盖

常用覆盖方式：

```bash
CUDA_VISIBLE_DEVICES=1 \
SSL_BATCH_SIZE=4 \
TRANSFER_EPOCHS=60 \
TRANSFER_STEPS_PER_EPOCH=400 \
RADAR_VIEWS=16 \
bash run_phase1b_full_grl_w1e4_tmux.sh
```

如果 SSL 阶段 OOM，按以下顺序降低资源占用：

1. `SSL_BATCH_SIZE=4`
2. `CHUNKS_PER_NIGHT=4`
3. `CHUNK_EPOCHS=8`

## Patience 策略

当前 `phase1.transfer_train` 没有暴露 early-stopping 参数。full 训练时保留 top-k checkpoints 和每 5 epoch snapshot，同时在 tmux 中监控 validation loss。

medium/full 的 patience 建议按 10 到 15 个 epoch 无新 best 控制。脚本训练结束后会检查最后一个 epoch 与 best validation-loss epoch 的间隔；如果间隔大于等于 `PATIENCE_WARN`，会输出警告。

## Checkpoint 选择规则

full 阶段不能用 test split 选择 checkpoint。medium 的 epoch 9 是通过 top-k test evaluation 发现的 exploratory result，这可以用于 medium 阶段探索和确定 full 候选配置，但 full-scale 正式验证必须只用 validation 选择 checkpoint。

full 阶段流程：

- 在 `val` split 上评估 top-k checkpoints。
- 按预先声明的 validation composite 选择 checkpoint。
- 对选中的 checkpoint 只运行一次 frozen `test` evaluation。

最终关键文件：

```text
phase1_runs/phase1b_full/grl_w1e4_float32/validation_composite_selection.json
phase1_runs/phase1b_full/grl_w1e4_float32/eval_report.json
```

## 补跑 post-eval

如果 full transfer 已经训练完成，但脚本在 post-eval 阶段中断，不要重新训练。只补跑 validation top-k evaluation 和 frozen test evaluation。

补跑脚本：

```text
run_phase1b_full_post_eval.sh
```

脚本默认路径：

```text
RUN_DIR=phase1_runs/phase1b_full/grl_w1e4_float32
FULL_CACHE_MANIFEST=phase1_cache/phase1b_full_cache_manifest.csv
RADAR_VIEWS=16
```

脚本行为：

- 读取 `transfer/top_checkpoints.csv`。
- 对 top-k checkpoints 跑 `val` evaluation。
- 已存在且完整的 `eval_val_top_rank_*.json` 会默认跳过，适合中断后断点续跑。
- 用 validation composite 写出 `validation_composite_selection.json`。
- 默认对 validation-selected checkpoint 跑一次 frozen `test` evaluation。
- 已存在且完整的 `eval_report.json` 会默认跳过，避免误覆盖 test 结果。

在 tmux 中断点续跑：

```bash
cd /mnt/data4/wz/ResSleepNet
tmux new -s phase1b_full_post_eval
CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_post_eval.sh
```

如果确认要从头覆盖重跑 val top-k 和 frozen test：

```bash
cd /mnt/data4/wz/ResSleepNet
tmux new -s phase1b_full_post_eval_force
FORCE=1 CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_post_eval.sh
```

如果只想重跑/补齐 `val` top-k，不跑 test：

```bash
RUN_TEST=0 CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_post_eval.sh
```

实时监控 post-eval 进程、GPU 占用和主日志：

```bash
watch -n 20 'date; pgrep -af "[r]un_phase1b_full_post_eval.sh|[p]hase1.evaluate" || true; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader; tail -n 30 phase1_runs/phase1b_full/grl_w1e4_float32/post_eval_manual.log'
```

查看当前单个 evaluate 子任务日志：

```bash
tail -f phase1_runs/phase1b_full/grl_w1e4_float32/eval_val_top_rank_1_epoch_005.log
```

post-eval 完成后查看最终关键指标：

```bash
python - <<'PY'
import json
from pathlib import Path

report = json.load(Path("phase1_runs/phase1b_full/grl_w1e4_float32/eval_report.json").open())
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
    print(f"{key}: {report.get(key)}")
PY
```

注意：不要根据 frozen test 结果再回头改选 checkpoint。test split 只用于最终一次报告。

## Full no-domain baseline

full no-domain baseline 用来判断 GRL full 结果是否真的优于保守配置。该实验复用已经完成的 full SSL checkpoint，不重跑 manifest/cache/SSL。

脚本：

```text
run_phase1b_full_no_domain_tmux.sh
```

默认输出：

```text
phase1_runs/phase1b_full/no_domain_baseline_20epoch/
phase1_runs/phase1b_full/no_domain_baseline_20epoch/transfer/
phase1_runs/phase1b_full/no_domain_baseline_20epoch/validation_composite_selection.json
phase1_runs/phase1b_full/no_domain_baseline_20epoch/eval_report.json
```

默认配置：

```text
init weights = phase1_runs/phase1b_full/ssl/sleepnet_ssl_best
cache manifest = phase1_cache/phase1b_full_cache_manifest.csv
mode = radar
epochs = 20
steps_per_epoch = 400
val_steps = 100
batch_size = 1
lr = 1e-5
ahi_weight = 0.0
domain_weight = 0.0
clipnorm = 1.0
save_top_k = 3
snapshot_every_epochs = 5
radar_views = 16
```

在 tmux 中启动：

```bash
cd /mnt/data4/wz/ResSleepNet
tmux new -s phase1b_full_no_domain
CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_no_domain_tmux.sh
```

如果训练已经完成，但 post-eval 中断，只补跑/断点续跑 post-eval：

```bash
cd /mnt/data4/wz/ResSleepNet
tmux new -s phase1b_full_no_domain_eval
POST_EVAL_ONLY=1 CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_no_domain_tmux.sh
```

如果确认要覆盖重跑 no-domain baseline，请换新目录或显式设置 `RUN_DIR`。不要覆盖已经用于报告的 baseline：

```bash
RUN_DIR=phase1_runs/phase1b_full/no_domain_baseline_20epoch_rerun01 \
CUDA_VISIBLE_DEVICES=1 \
bash run_phase1b_full_no_domain_tmux.sh
```

实时监控 no-domain 训练和 post-eval：

```bash
watch -n 20 'date; pgrep -af "[r]un_phase1b_full_no_domain_tmux.sh|[p]hase1.transfer_train|[p]hase1.evaluate" || true; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader; tail -n 20 phase1_runs/phase1b_full/no_domain_baseline_20epoch/transfer_train.log 2>/dev/null; tail -n 20 phase1_runs/phase1b_full/no_domain_baseline_20epoch/post_eval_manual.log 2>/dev/null'
```

查看最终 no-domain frozen test 关键指标：

```bash
python - <<'PY'
import json
from pathlib import Path

report = json.load(Path("phase1_runs/phase1b_full/no_domain_baseline_20epoch/eval_report.json").open())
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
    print(f"{key}: {report.get(key)}")
PY
```

比较时只比较 validation-selected checkpoint 的 frozen test 指标。不要用 test 结果反选 no-domain 或 GRL checkpoint。

## 可选可视化

默认不生成可视化。需要可视化时再显式开启：

```bash
RUN_VISUALIZE=1 CUDA_VISIBLE_DEVICES=1 bash run_phase1b_full_grl_w1e4_tmux.sh
```
