# Phase 1B: 正式 Pseudo-Radar Transfer 训练、评估与可视化验收

## 0. 阶段定位

Phase 1A 已完成工程闭环和 smoke test，但 smoke test 只证明代码路径可运行，不证明“SHHS 呼吸带 -> 伪毫米波雷达 -> ResSleepNet 迁移训练”有效。

Phase 1B 的目标是在更大规模 SHHS nights 上完成正式 pseudo-radar transfer 训练、评估和可视化报告，判断 Phase 1 是否可以作为 Phase 2 真实雷达适配的可靠初始化。

本阶段仍不进入 Phase 2，不使用真实毫米波雷达数据，不改变 ResSleepNet 主输入契约：

- 输入: `[batch, 1228800, 1]`
- 睡眠分期输出: `[batch, 1200, 4]`
- AHI 输出: `[batch, 1]`
- domain 输出: `[batch, 5]`

## 1. Smoke、Pilot、Medium、Full 的区别

| 阶段 | 目的 | 规模 | 结论效力 |
|---|---:|---:|---|
| smoke test | 验证代码、shape、GPU、checkpoint、eval schema | 1 到少量 nights，1 epoch 或 1 step | 不能证明有效 |
| pilot training | 验证训练动态、日志、显存、可视化报告、指标是否合理 | 100 到 300 nights | 只能作为可行性结论 |
| medium training | 第一次判断 pseudo-radar transfer 是否有效 | 1000 到 2000 nights | 可作为中期效果结论 |
| full training | 训练 Phase 1 最终 checkpoint | 尽可能使用全部可用 SHHS nights | Phase 1B 正式结论 |

## 2. 数据与划分原则

- 先生成 full master manifest，再从中派生 pilot/medium/full 使用的 cache manifest。
- train/val/test 必须是 subject-level split。
- pilot/medium 只限制训练规模，不允许把 val/test 混入训练。
- clean respiratory cache 落盘；pseudo-radar view 训练时在线生成。
- 正式训练循环禁止直接读取 EDF。
- 每个 run 必须记录 manifest、cache manifest、seed、checkpoint、GPU id、batch size、steps per epoch、radar views。

## 3. 三个训练规模

| 规模 | manifest/cache | chunk SSL | transfer | validation | checkpoint |
|---|---|---:|---:|---|---|
| pilot | 100 到 300 total/train-focused nights；输出 `phase1_cache/phase1b_pilot_cache_manifest.csv` | 5 到 20 epochs；`chunk_epochs=16`；`chunks_per_night=8`；`batch_size=8`；`steps_per_epoch` 不得为 1 | 5 到 20 epochs；full-night `batch_size=1`；`steps_per_epoch` 不得为 1 | val 至少覆盖多个 nights；最终 `radar_views>=8` | 保存 `sleepnet_ssl_best/last`、`sleepnet_transfer_best/last` |
| medium | 1000 到 2000 nights | 30 到 50 epochs；batch 8 到 16 | 40 到 60 epochs；batch 1 | val 至少 200 nights；每 5 epoch 可做 multi-view eval | 保存 best、last、top-3、每 5 epoch 快照 |
| full | 全部可用 SHHS nights | 50 到 80 epochs | 60 到 100 epochs | 完整 val 和冻结后的完整 test；`radar_views>=16` | 保存 final best、last、eval-composite best、manifest hash |

## 4. Phase 1B Pilot Visual Run 设计

Pilot visual run 是报告功能和训练动态的正式试运行，不是 full training。

### 4.1 Manifest 和 Cache

```bash
python -m phase1.shhs_manifest \
  --data-root data \
  --output phase1_cache/phase1b_master_manifest.csv \
  --seed 42

python -m phase1.preprocess \
  --manifest phase1_cache/phase1b_master_manifest.csv \
  --output-dir phase1_cache/phase1b_pilot_clean \
  --output-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --max-nights 300
```

验收要求：

- `phase1b_pilot_cache_manifest.csv` 中可用 nights 为 100 到 300。
- `split` 字段存在，且来自 subject-level split。
- train/val/test 均至少有样本；如果 `--max-nights` 导致 split 严重不均衡，应从 master manifest 重新抽样。

### 4.2 Chunk SSL

```bash
python -m phase1.ssl_chunk_pretrain \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --init-weights pretrained_model/best_model/best_model \
  --output-dir phase1_runs/phase1b_pilot/ssl \
  --batch-size 8 \
  --chunk-epochs 16 \
  --chunks-per-night 8 \
  --epochs 10 \
  --steps-per-epoch 100 \
  --val-steps 20 \
  --log-csv phase1_runs/phase1b_pilot/ssl_log.csv
```

验收要求：

- 不再使用 `steps-per-epoch=1`。
- 至少完成多个 epoch 或多个 steps。
- 保存 `phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best`。
- 保存 `phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_last`。
- 保存标准 CSV 日志 `phase1_runs/phase1b_pilot/ssl_log.csv`。

### 4.3 Supervised Pseudo-Radar Transfer

```bash
python -m phase1.transfer_train \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --init-weights phase1_runs/phase1b_pilot/ssl/sleepnet_ssl_best \
  --output-dir phase1_runs/phase1b_pilot/transfer \
  --mode radar \
  --use-gradient-reversal \
  --batch-size 1 \
  --epochs 10 \
  --steps-per-epoch 200 \
  --val-steps 40 \
  --log-csv phase1_runs/phase1b_pilot/train_log.csv
```

验收要求：

- 不再使用 `steps-per-epoch=1`。
- 保存 `phase1_runs/phase1b_pilot/transfer/sleepnet_transfer_best`。
- 保存 `phase1_runs/phase1b_pilot/transfer/sleepnet_transfer_last`。
- 保存标准 CSV 日志 `phase1_runs/phase1b_pilot/train_log.csv`。
- 日志中 `nan_or_inf=0`。

### 4.4 Evaluation

```bash
python -m phase1.evaluate \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/transfer/sleepnet_transfer_best \
  --output-json phase1_runs/phase1b_pilot/eval_report.json \
  --radar-views 8 \
  --split test
```

验收要求：

- 生成 `phase1_runs/phase1b_pilot/eval_report.json`。
- 报告至少包含 pseudo-radar sleep accuracy、macro-F1、Cohen kappa、AHI MAE/RMSE/correlation、clean belt 指标、多 view 一致性和 breath-rate QC。

## 5. 可视化实验报告入口

新增报告入口：

```bash
python -m phase1.visualize_experiment \
  --eval-report phase1_runs/phase1b_pilot/eval_report.json \
  --train-log phase1_runs/phase1b_pilot/train_log.csv \
  --ssl-log phase1_runs/phase1b_pilot/ssl_log.csv \
  --cache-manifest phase1_cache/phase1b_pilot_cache_manifest.csv \
  --weights phase1_runs/phase1b_pilot/transfer/sleepnet_transfer_best \
  --output-dir phase1_runs/phase1b_pilot/figures \
  --radar-views 8 \
  --run-kind "pilot visual run" \
  --oom-status no
```

### 5.1 必须生成的文件

- `phase1_runs/phase1b_pilot/figures/training_curves.png`
- `phase1_runs/phase1b_pilot/figures/ssl_curves.png`
- `phase1_runs/phase1b_pilot/figures/confusion_matrix_pseudo_radar.png`
- `phase1_runs/phase1b_pilot/figures/clean_vs_radar_metrics.png`
- `phase1_runs/phase1b_pilot/figures/ahi_scatter.png`
- `phase1_runs/phase1b_pilot/figures/hypnogram_examples.png`
- `phase1_runs/phase1b_pilot/figures/radar_multiview_consistency.png`
- `phase1_runs/phase1b_pilot/figures/signal_psd_examples.png`
- `phase1_runs/phase1b_pilot/figures/summary.md`

### 5.2 可视化覆盖范围

可视化和 summary 必须覆盖：

- sleep accuracy
- macro-F1
- Cohen kappa
- AHI MAE/RMSE/correlation
- clean belt 输入指标
- pseudo-radar 输入指标
- 多 simulator view 一致性
- breath-rate QC
- confusion matrix
- SSL loss 曲线
- transfer training loss 曲线
- validation loss 和 validation sleep accuracy 曲线

### 5.3 Summary 内容要求

`summary.md` 必须写清楚：

- 本次实验是 pilot visual run，不是 full training。
- 使用了多少 nights，以及 train/val/test split nights。
- SSL 训练了多少 epoch、steps per epoch、batch size、chunk epochs。
- transfer 训练了多少 epoch、steps per epoch、batch size。
- 最佳 checkpoint 路径。
- 关键指标。
- 是否有 NaN/Inf。
- 是否有 OOM。
- 是否存在模型塌缩迹象。
- 是否建议进入 medium run。

## 6. 停止条件

出现以下任一情况，应停止当前 run，保留日志并回查：

- train 或 validation loss 出现 NaN/Inf。
- validation loss 长时间不下降：
  - pilot patience 8 epochs。
  - medium patience 10 epochs。
  - full patience 12 到 15 epochs。
- clean belt 保持能力严重退化：
  - macro-F1 或 kappa 相比 clean baseline 下降超过 5 个百分点。
  - 或 AHI MAE 增加超过 15%。
- pseudo-radar 多视图不稳定：
  - mean probability std > 0.08。
  - stage disagreement rate > 15% 到 20%。
  - AHI view std > 5 或超过预测均值 25%。
- breath-rate QC 失败：
  - mean clean/radar breath-rate error > 3 bpm。
  - 或超过 10% views 落在非生理呼吸率范围。
- RTX 3090 OOM：
  - 优先降低 SSL batch size。
  - 再降低 chunks per night。
  - 再降低 chunk epochs。
  - 再降低 transfer steps per epoch。
  - 最后考虑冻结更多模型层。

## 7. RTX 3090 资源配置

- 优先使用空闲 RTX 3090。
- 保持 mixed precision。
- full-night transfer 默认 `batch_size=1`。
- chunk SSL 默认 `batch_size=8`，稳定后可试 16。
- evaluation 多 view 顺序执行，不把多个 full-night view 同时堆进显存。
- 每个 run 记录 `nvidia-smi`、TensorFlow GPU 可见性、显存峰值、batch size、steps per epoch、radar views。

## 8. Phase 1B Pilot 通过标准

Pilot visual run 只有同时满足以下条件才算通过：

- pilot cache manifest 可用 nights 为 100 到 300。
- subject-level split 保持有效。
- SSL 和 transfer 都不是 1-step smoke run。
- SSL 和 transfer 均保存 best/last checkpoint。
- SSL 和 transfer 均保存标准 CSV 日志。
- `eval_report.json` 生成成功。
- 8 个必需 PNG 和 `summary.md` 生成成功。
- `summary.md` 明确标记这是 pilot visual run，不是 full training。
- 日志和 eval report 中无 NaN/Inf。
- 没有 OOM。
- 没有明显模型塌缩。
- 多 simulator view 一致性和 breath-rate QC 未触发停止阈值。

Pilot 通过后，才建议进入 medium run。Pilot 不通过时，不应扩大规模，应先修复数据、simulator、训练动态或资源配置问题。

## 9. Phase 1B 完成标准

Phase 1B 正式完成必须满足：

- pilot、medium、full 三个规模的 manifest/cache/training/evaluation/report 产物可复现。
- medium 至少显示 pseudo-radar transfer 相比原始 checkpoint 在 pseudo-radar 输入上有明确提升。
- full training 产出最终 `sleepnet_transfer_best` 和完整 `eval_report.json`。
- full report 包含所有可视化图像和 `summary.md`。
- final checkpoint 在 pseudo-radar test split 上报告 sleep accuracy、macro-F1、kappa、AHI MAE/RMSE/correlation、多 view 稳定性、breath-rate QC。
- clean belt 性能没有触发严重退化阈值。
- 多 simulator view prediction variance 没有触发不稳定阈值。
- 没有 NaN/Inf、不可解释的 validation 崩溃或未处理 OOM。
- 单张 RTX 3090 可以完成训练与评估。

满足以上标准后，Phase 1 才能视为正式完成，并可进入 Phase 2 真实毫米波雷达适配。
