# ResSleepNet 迁移到毫米波雷达模态 Phase 1 任务书

## 0. 项目目标与边界

本项目第一阶段目标是：在没有有标签毫米波雷达睡眠数据的前提下，利用 SHHS 多导睡眠呼吸带数据，构建可复现的“呼吸带到伪毫米波雷达”迁移训练流程，使 ResSleepNet 能在雷达解调后的一维呼吸代理信号上工作。

本阶段默认不改变 ResSleepNet 主输入形状，仍使用整夜一维输入 `[1200*1024, 1]`。本阶段目标雷达表示为已解调的一维呼吸位移/相位代理信号，不处理原始 I/Q、range-Doppler cube 或多天线雷达张量。

## 1. 环境与基线确认

### 任务

确认当前项目代码、依赖、SHHS 数据目录、预训练权重、GPU 环境是否满足 Phase 1 开发和训练条件。

### 验收范围

- 能定位并读取 `data/polysomnography/edfs/*`、`annotations-events-*`、`datasets/*.csv`。
- 能加载现有 `pretrained_model/best_model/best_model` 权重。
- 能确认 ResSleepNet 当前输入/输出约束：
  - 输入：`[batch, 1228800, 1]`
  - 睡眠分期输出：`[batch, 1200, 4]`
  - AHI 输出：`[batch, 1]`
  - domain 输出：`[batch, 5]`
- 能确认 GPU 是否可用于训练。

### 验收标准

- `python -m py_compile` 对新增 Phase 1 模块和改动文件通过。
- `nvidia-smi` 能在实际训练会话中返回 GPU 显存信息。
- 当前检查结果：
  - 沙箱内 `nvidia-smi` 无法访问 NVIDIA driver，且 `/dev/nvidia0`、`/dev/nvidiactl`、`/dev/nvidia-uvm` 不可见。
  - 沙箱外 `nvidia-smi` 可见两张 RTX 3090：
    - GPU 0: RTX 3090, 总显存 24576 MB, 已用 6285 MB, 可用 17840 MB, driver 580.159.03
    - GPU 1: RTX 3090, 总显存 24576 MB, 已用 18 MB, 可用 24107 MB, driver 580.159.03
  - 训练建议优先使用 GPU 1，或确保运行训练脚本的 shell/container 挂载了 `/dev/nvidia*`。

## 2. SHHS 样本清单构建

### 任务

从 SHHS EDF、XML annotation、CSV metadata 中构建每夜样本清单，明确数据路径、标签、AHI、可用呼吸通道和数据划分。

### 子任务

- 扫描 `shhs1`、`shhs2` EDF 文件。
- 解析受试者 ID、cohort、EDF 路径。
- 优先选择包含 `<SleepStage>` 的 annotation XML。
- 从 metadata CSV 中按优先级提取 AHI/RDI 指标。
- 检查呼吸通道可用性，优先级为 `THOR RES`、`ABDO RES`、`AIRFLOW`、`New Air`。
- 按 subject 级别划分 train/val/test，避免同一受试者泄漏。

### 交付物

- `manifest.csv`
- 每夜字段至少包括：`cohort`、`nsrrid`、`split`、`edf_path`、`annotation_path`、`available_channels`、`primary_channel`、`ahi`、`valid_label_epochs`、`has_required_inputs`。

### 验收标准

- 清单中可用样本 `has_required_inputs=True`。
- 每个可用样本具备 EDF、annotation、AHI、至少一个呼吸通道、至少一个有效睡眠标签 epoch。
- train/val/test 以 subject 为单位划分。
- 随机抽样 2 到 5 个样本，能成功解析 annotation 睡眠分期。

## 3. 呼吸带预处理与缓存

### 任务

将 SHHS 原始呼吸带信号转换为 ResSleepNet 兼容的整夜一维输入。

### 子任务

- 读取可用呼吸通道。
- 首选胸带和腹带组合；缺失时回退到气流通道。
- 对原始信号做去趋势、带通滤波、异常值处理、robust normalization。
- 重采样到 `1024/30 = 34.13 Hz`。
- 按 30 秒 epoch 切分，补齐或截断到 1200 epoch。
- 生成有效数据 mask 和 4 类 one-hot 睡眠标签。

### 交付物

- 每夜 `.npz` 缓存文件。
- 缓存字段至少包括：
  - `signal_respi`: `[1228800, 1]`
  - `is_data`: `[1200, 1]`
  - `sleep_label`: `[1200, 4]`
  - `sleep_label_int`: `[1200, 1]`
  - `AHI`: `[1, 1]`
  - `domain_label`: `[5]`
  - `metadata`
- `cache_manifest.csv`

### 验收标准

- 随机抽样缓存文件，所有数组 shape 符合约束。
- `signal_respi` 不含 NaN/Inf。
- `is_data` 和 `sleep_label` 的有效 epoch 对齐。
- 睡眠标签映射符合：
  - `0 -> Wake`
  - `1/2 -> Light`
  - `3/4 -> Deep`
  - `5 -> REM`
- 单夜预处理失败时记录错误，不影响其他样本继续处理。

## 4. 伪毫米波雷达模拟

### 任务

从 clean respiratory latent signal 生成雷达解调后的一维呼吸代理信号。

### 子任务

- 将归一化呼吸带映射为胸壁位移 `x(t)`。
- 使用 `phase = 4πx(t)/λ` 模拟 60 GHz 和 77 GHz 雷达相位。
- 加入 domain randomization：
  - 中心频率扰动
  - 胸壁位移幅度变化
  - SNR 变化
  - I/Q gain imbalance
  - I/Q phase imbalance
  - DC clutter
  - multipath
  - colored noise
  - baseline drift
  - motion spike
  - dropout
  - range-bin leakage
  - unwrap error
- 输出一维 radar-like respiratory waveform。

### 交付物

- 在线伪雷达生成器。
- simulator metadata。
- 5 类 domain label：
  - `belt_clean`
  - `radar_60_clean`
  - `radar_60_noisy`
  - `radar_77_clean`
  - `radar_77_noisy`

### 验收标准

- 输入 clean signal 后输出 shape 为 `[1228800, 1]`。
- 输出不含 NaN/Inf。
- 多次生成同一夜样本时，波形存在合理差异。
- 主呼吸频率范围保持在生理合理区间。
- 不生成或依赖原始 I/Q、range-Doppler、雷达 cube。

## 5. 数据集管线

### 任务

构建训练时可直接消费缓存和在线伪雷达增强的 `tf.data` 数据流。

### 子任务

- 构建监督训练数据集：
  - belt 模式
  - radar 模式
  - mixed 模式
- 构建 paired-view SSL 全夜数据集。
- 构建 chunk 级 SSL 数据集，用于降低显存压力。
- 支持 shuffle、repeat、batch、prefetch。

### 交付物

- 监督训练 batch：
  - `x`: `[batch, 1228800, 1]`
  - `sleep_label`: `[batch, 1200, 4]`
  - `is_data`: `[batch, 1200, 1]`
  - `AHI`: `[batch]`
  - `domain_label`: `[batch, 5]`
- SSL 全夜 batch：
  - `belt_view`: `[batch, 1228800, 1]`
  - `radar_view`: `[batch, 1228800, 1]`
  - `is_data`: `[batch, 1200, 1]`
- SSL chunk batch：
  - `belt_chunk`: `[batch, chunk_epochs*1024, 1]`
  - `radar_chunk`: `[batch, chunk_epochs*1024, 1]`

### 验收标准

- 三类数据集均能取出首个 batch。
- batch dtype 和 shape 与模型输入一致。
- 在线伪雷达生成不写入磁盘。
- 训练循环中不直接读取 EDF。

## 6. 自监督预训练

### 任务

在无真实雷达标签情况下，学习 clean belt view 与 pseudo-radar view 的共享表示。

### 子任务

- 复用 ResSleepNet 共享 encoder。
- 构建 paired-view SSL：
  - 同一夜/同一片段 belt 与 pseudo-radar 为正样本。
  - 不同样本作为负样本。
- 加入 epoch-level alignment loss。
- 加入 masked reconstruction / denoising loss。
- batch 大于 1 时启用 InfoNCE；batch 为 1 时保留 alignment 与 reconstruction。

### 交付物

- SSL 初始化后的 ResSleepNet encoder 权重。
- projection head 权重。
- reconstruction head 权重。
- 训练日志，包括总 loss、contrastive loss、alignment loss、reconstruction loss、validation loss。

### 验收标准

- 能从 SHHS checkpoint 初始化。
- SSL 训练至少完成一个 epoch 或一个小规模 smoke run。
- validation loss 可正常计算。
- 输出 checkpoint 能被后续迁移训练脚本加载。
- RTX 3090 上默认 batch size 1 不应 OOM；若使用 chunk SSL，可逐步增大 batch。

## 7. 监督迁移训练

### 任务

使用 pseudo-radar 输入和 SHHS PSG 标签，将 ResSleepNet 迁移到雷达呼吸代理模态。

### 子任务

- 从原始 SHHS checkpoint 或 SSL checkpoint 初始化。
- 使用 pseudo-radar 样本进行 sleep staging 和 AHI 监督训练。
- 保留 SHHS 标签作为监督真值，不生成雷达伪标签。
- 前若干 epoch 冻结 sleep/AHI heads，优先适配输入和共享 encoder。
- 后续解冻全模型低学习率微调。
- 可选启用 Gradient Reversal，让 domain head 学习模态不变特征。

### 交付物

- `sleepnet_transfer_best` checkpoint。
- `sleepnet_transfer_last` checkpoint。
- 每 epoch 的训练/验证 loss、sleep accuracy、AHI loss、domain loss。

### 验收标准

- 训练脚本能使用 `radar` 和 `mixed` 模式启动。
- 验证集 sleep loss、AHI loss、domain loss 均可正常记录。
- checkpoint 可被评估脚本加载。
- 训练过程中无 NaN/Inf loss。
- 显存使用在单张 RTX 3090 可承受范围内，默认优先 batch size 1。

## 8. 评估与质量控制

### 任务

在没有真实有标签雷达数据时，建立可判断 Phase 1 是否有效的评估体系。

### 子任务

- 在 held-out SHHS 样本上生成多视图 pseudo-radar。
- 评估睡眠分期：
  - accuracy
  - macro-F1
  - Cohen kappa
  - confusion matrix
- 评估 AHI：
  - MAE
  - RMSE
  - correlation
- 评估伪雷达质量：
  - clean 与 radar 主呼吸频率差异
  - 多 simulator view 预测概率方差
- 评估灾难性遗忘：
  - clean belt 输入性能不应严重退化。

### 交付物

- `eval_report.json`
- confusion matrix
- 多视图一致性指标
- AHI 误差指标

### 验收标准

- 评估脚本能在 test split 上完整运行。
- 报告包含 sleep、AHI、consistency、breath-rate QC 指标。
- 不只依赖训练 loss 判断效果。
- 多视图预测方差异常升高时，需要回查 simulator 参数范围。

## 9. GPU 资源优化与运行策略

### 任务

在 RTX 3090 资源下稳定运行预处理、SSL 和迁移训练。

### 子任务

- EDF 只在预处理阶段读取，训练阶段只读缓存。
- clean respiratory cache 落盘，伪雷达在线生成。
- 保留 mixed precision。
- full-night 训练默认 batch size 1。
- chunk SSL 用于扩大 batch 和加速表征学习。
- 使用 validation smoke run 先确认显存，再启动长训练。

### 验收范围

- 资源记录包含 GPU 型号、显存、batch size、steps per epoch、是否 mixed precision。
- 出现 OOM 时优先降低：
  - batch size
  - steps per epoch
  - radar views
  - chunk epochs

### 验收标准

- 当前服务器沙箱外可见两张 RTX 3090，GPU 1 当前空闲显存约 24.1 GB，适合作为默认训练设备。
- 实际训练前应在训练 shell 中确认：
  - `nvidia-smi` 可用
  - TensorFlow 能看到 GPU
  - 首个 batch 前向/反向可完成

## 10. Phase 1 完成标准

Phase 1 只有在以下条件全部满足时才算完成：

- SHHS manifest 可稳定生成。
- 至少一个 train/val/test 子集完成 clean respiratory cache。
- 伪雷达模拟器可在线生成多域 radar-like waveform。
- 监督和 SSL 数据集都能输出符合 ResSleepNet 输入约束的 batch。
- SSL 预训练能产生可加载 checkpoint。
- pseudo-radar supervised transfer 能完成最小训练闭环。
- 评估脚本能产出 `eval_report.json`。
- 训练环境能确认实际 GPU 可用，且不会在首个 smoke run 中 OOM。

