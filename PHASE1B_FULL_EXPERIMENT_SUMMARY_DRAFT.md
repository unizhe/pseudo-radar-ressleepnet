# Phase1B Full 实验总结草稿

生成日期：2026-06-11  
更新日期：2026-06-13  
状态：草稿，已纳入 `no_domain_baseline_20epoch` 与 `grl_w1e4_float32` 的 validation 选择和 frozen test 结果。两个 run 都使用 validation split 选择 checkpoint，并只对选中 checkpoint 做 test split 评估。

## 1. 实验目的与背景

这个实验属于 ResSleepNet 迁移到毫米波雷达模态的 Phase 1 full-scale 验证。核心问题是：

> 在没有真实、有标签毫米波雷达睡眠数据的情况下，能否利用 SHHS 的多导睡眠呼吸带数据，训练出一个能够处理“雷达解调后一维呼吸代理信号”的 ResSleepNet 模型？

这里涉及三个背景概念：

- `PSG`：polysomnography，多导睡眠监测。临床睡眠研究通常用脑电、眼电、肌电、呼吸、血氧等多种传感器标注睡眠阶段和呼吸事件。
- `SHHS`：Sleep Heart Health Study，一个公开睡眠研究数据集。本实验使用 SHHS 中的呼吸带信号、睡眠分期标注和 AHI/RDI 指标。
- `ResSleepNet`：当前项目中的睡眠分期与 AHI 估计模型。它原本消费整夜一维输入，输入形状固定为 `[1200*1024, 1]`。

本阶段的目标不是直接处理真实毫米波雷达硬件输出，也不是训练原始雷达 I/Q、range-Doppler 或雷达 cube 模型。Phase 1 的目标更保守：先把 SHHS 呼吸带信号转成“伪毫米波雷达呼吸波形”，验证迁移训练流程是否可行。

这样做的必要性：

- 真实有标签雷达睡眠数据很难获得，尤其是同时带有 PSG 标注的数据。
- SHHS 有大规模 PSG 标签，可以提供可靠的睡眠阶段和 AHI 监督信号。
- 呼吸带和毫米波雷达都能反映胸腹呼吸运动，因此可以先学习“呼吸代理信号到睡眠状态”的关系。
- 先使用一维解调后呼吸代理信号，可以复用 ResSleepNet 的现有输入格式，降低 Phase 1 的工程风险。

## 2. 数据集、标签和模态

### 2.1 SHHS 数据来源

本实验使用 `phase1_cache/phase1b_full_cache_manifest.csv` 对应的 full cache。数据来自 SHHS 的三类文件：

| 来源 | 作用 | 为什么需要 |
| --- | --- | --- |
| EDF | 存放整夜生理信号，例如呼吸带、气流等原始波形 | 这是模型输入的来源 |
| XML annotation | 存放每 30 秒 epoch 的睡眠阶段标注 | 这是 sleep staging 的监督标签 |
| metadata CSV | 存放 AHI/RDI 等夜级指标 | 这是 AHI 估计任务的监督标签 |

`EDF` 是 European Data Format，是睡眠和生理信号领域常见的数据格式。一个 EDF 文件包含多个通道，每个通道有自己的采样率和信号名称。

### 2.2 选用的 SHHS 模态

本实验使用 SHHS 的呼吸相关通道，优先级为：

1. `THOR RES`：胸带 respiratory inductance plethysmography，反映胸部呼吸运动。
2. `ABDO RES`：腹带 respiratory inductance plethysmography，反映腹部呼吸运动。
3. `AIRFLOW`：气流通道。
4. `New Air`：另一个气流相关通道。

预处理时优先组合 `THOR RES` 和 `ABDO RES`。如果胸带或腹带缺失，则回退到可用的气流通道。

这样做的必要性：

- 胸带和腹带直接反映胸腹位移，与毫米波雷达看到的胸壁运动更接近。
- 气流通道也与呼吸相关，但它测的是空气流动，不是身体表面位移，因此作为回退方案更合适。
- 使用通道优先级可以让样本构建可复现，避免每次训练随机选不同通道。

### 2.3 睡眠标签映射

SHHS 原始睡眠阶段使用如下编码：

| SHHS 原始阶段 | 本实验映射 | 说明 |
| --- | --- | --- |
| `0` | `Wake` | 清醒 |
| `1` / `2` | `Light` | N1/N2 浅睡 |
| `3` / `4` | `Deep` | N3/N4 深睡 |
| `5` | `REM` | 快速眼动睡眠 |

ResSleepNet 输出 4 类睡眠阶段，所以 `N1` 和 `N2` 合并为 `Light`，`N3` 和旧标准中的 `N4` 合并为 `Deep`。

这样做的必要性：

- 当前 ResSleepNet 的 sleep head 输出为 `[batch, 1200, 4]`，必须使用 4 类标签。
- 合并 N1/N2、N3/N4 可以降低标签稀疏和跨标注标准差异带来的不稳定。
- 保持和已有 ResSleepNet 训练设置一致，方便加载预训练权重和比较结果。

### 2.4 AHI 标签

`AHI` 是 apnea-hypopnea index，中文通常称为呼吸暂停低通气指数。它表示平均每小时睡眠中呼吸暂停和低通气事件的次数，是睡眠呼吸障碍严重程度的重要指标。

本流程从 metadata CSV 中按优先级读取 AHI/RDI 相关列，例如 `ahi_a0h3`、`ahi_a0h4`、`rdi3p`、`rdi4p`、`slp_rdi` 等。

这样做的必要性：

- 睡眠分期是 epoch 级别任务，而 AHI 是整夜级别任务，两者可以互补。
- AHI 能衡量模型是否不仅学会分类睡眠阶段，也保留了呼吸异常相关信息。
- SHHS 不同发布版本中 AHI/RDI 字段不完全一致，所以需要有固定优先级。

## 3. 预处理与缓存

### 3.1 Manifest 构建

Manifest 是每一夜样本的清单。full manifest 当前规模如下：

| split | nights |
| --- | ---: |
| train | 6780 |
| val | 833 |
| test | 831 |
| total | 8444 |

所有 8444 夜样本都满足 `has_required_inputs=True`，并且在 full cache manifest 中 `preprocess_ok=True`。

Manifest 中关键字段包括：

- `cohort`：SHHS 子队列，例如 `shhs1` 或 `shhs2`。
- `nsrrid`：样本 ID。
- `subject_id`：受试者 ID，用于 subject-level split。
- `edf_path`：EDF 信号文件路径。
- `annotation_path`：XML 标注路径。
- `available_channels`：可用呼吸通道。
- `primary_channel`：首选呼吸通道。
- `ahi`：夜级 AHI/RDI 标签。
- `valid_label_epochs`：有效睡眠阶段 epoch 数。
- `split`：train/val/test 划分。

这样做的必要性：

- 训练前必须明确每一夜数据有哪些输入、标签和路径。
- 按 subject 划分 train/val/test 可以避免同一受试者的数据泄漏到多个 split。
- Manifest 让后续预处理、训练和评估都使用同一批样本，保证可复现。

### 3.2 Clean respiratory cache

每一夜的呼吸信号被预处理成固定长度的 `.npz` 缓存。一个样本的关键数组形状如下：

| 字段 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| `signal_respi` | `(1228800, 1)` | `float32` | 整夜一维 clean 呼吸代理信号 |
| `is_data` | `(1200, 1)` | `uint8` | 哪些 30 秒 epoch 有有效信号和标签 |
| `sleep_label` | `(1200, 4)` | `float32` | 4 类 one-hot 睡眠标签 |
| `sleep_label_int` | `(1200, 1)` | `int16` | 整数睡眠标签 |
| `AHI` | `(1, 1)` | `float32` | 夜级 AHI 标签 |
| `domain_label` | `(5,)` | `float32` | 模态域标签，clean belt 为第 0 类 |

`1228800 = 1200 * 1024`。其中：

- `1200` 表示最多保留 1200 个 30 秒 epoch，也就是 10 小时。
- `1024` 表示每个 30 秒 epoch 内重采样为 1024 个点。
- 目标采样率为 `1024 / 30 = 34.1333 Hz`。

这样做的必要性：

- ResSleepNet 的输入合同固定为 `[batch, 1228800, 1]`，所以每夜必须补齐或截断到同一长度。
- 训练阶段只读缓存，不再反复读 EDF，可以减少 I/O 和解析成本。
- `is_data` mask 能避免 padding 或无效标签参与 loss 计算。
- 所有信号转成 `float32` 且去除 NaN/Inf，可以降低训练时数值错误风险。

### 3.3 预处理信号处理步骤

预处理主要做了：

1. 读取呼吸通道。
2. 胸带和腹带可用时进行组合。
3. 去趋势、带通滤波、异常值处理。
4. robust normalization，使用中位数和 IQR 做归一化。
5. 重采样到 `34.1333 Hz`。
6. 切分到 30 秒 epoch，并对齐睡眠标签。
7. 补齐或截断到 1200 epoch。

这样做的必要性：

- 去趋势和带通滤波可以突出呼吸频段，减少慢漂移和高频噪声。
- robust normalization 不依赖原始呼吸带的绝对幅值，因为 SHHS 呼吸带幅值不是物理位移标定值。
- 统一采样率和长度是批量训练的前提。
- 标签对齐保证第 `i` 个 30 秒信号片段对应第 `i` 个睡眠阶段标签。

## 4. 伪毫米波雷达模态

### 4.1 本实验中的“毫米波雷达”是什么数据形式

本阶段的雷达输入不是原始雷达数据。具体来说：

- 不是 raw `I/Q` 复数基带序列。
- 不是 range-Doppler map。
- 不是 range-angle map。
- 不是多天线 radar cube。
- 不是带距离 bin、速度 bin、天线维度的张量。

本阶段使用的是“解调后的整夜一维呼吸代理波形”，也就是模拟雷达已经从胸壁微位移中提取出一个类似呼吸位移或相位变化的时间序列。它的最终 shape 仍然是：

```text
[1228800, 1]
```

因此，这里的“雷达模态”更准确地说是：

> pseudo-mmWave demodulated 1D respiratory proxy signal

中文可以理解为：

> 伪毫米波雷达解调后一维呼吸代理信号

这样做的必要性：

- 现有 ResSleepNet 只能接收整夜一维输入，不能直接处理 radar cube。
- 睡眠监测中，毫米波雷达常通过胸壁微动估计呼吸节律；Phase 1 先验证这一层呼吸代理信号是否足够支持睡眠分期和 AHI 估计。
- 先处理一维代理信号，可以把问题拆成两步：第一步验证迁移学习可行，第二步再考虑真实雷达前端和多维雷达表示。

### 4.2 从呼吸带到伪雷达的物理启发模拟

伪雷达生成器从 clean respiratory signal 出发，构造一个模拟的胸壁位移 `x(t)`，再用毫米波雷达相位关系模拟观测：

```text
phase = 4*pi*x(t)/lambda
```

其中：

- `lambda` 是雷达波长。
- 60 GHz 和 77 GHz 是常见毫米波雷达中心频率。
- 因为雷达发射和接收有往返路径，所以相位中出现 `4*pi`。

模拟器再加入多个随机扰动：

| 随机因素 | 含义 | 为什么需要 |
| --- | --- | --- |
| center frequency | 60/77 GHz 附近扰动 | 模拟不同雷达硬件 |
| chest displacement | 胸壁位移幅度 | 呼吸幅度因人而异 |
| `SNR` | signal-to-noise ratio，信噪比 | 模拟 clean/noisy 场景 |
| I/Q gain imbalance | I/Q 两路增益不平衡 | 模拟硬件非理想 |
| I/Q phase imbalance | I/Q 相位不平衡 | 模拟解调误差 |
| DC clutter | 静态杂波 | 模拟环境反射 |
| multipath | 多径 | 模拟墙面/床/人体其他部位反射 |
| colored noise | 有色噪声 | 模拟非白噪声干扰 |
| baseline drift | 基线漂移 | 模拟姿态变化或慢漂 |
| motion spike | 突发体动 | 睡眠中常见大动作 |
| dropout | 短时信号丢失 | 模拟跟踪失败 |
| range leakage | 距离 bin 泄漏 | 模拟距离维分离不完美 |
| unwrap error | 相位展开误差 | 模拟相位解包不稳定 |

最后输出仍被带通到呼吸频段并 robust normalize，得到一维 radar-like waveform。

这样做的必要性：

- 如果只用 clean 呼吸带训练，模型可能过度依赖呼吸带的干净形态，迁移到雷达时不稳。
- domain randomization 让模型看到多种可能雷达观测形态，降低对某一种模拟参数的过拟合。
- clean/noisy、60/77 GHz 的随机域标签可以配合 domain head 和 GRL 做域适配实验。

### 4.3 Domain label

本实验定义 5 类 domain：

| index | domain name | 含义 |
| ---: | --- | --- |
| 0 | `belt_clean` | clean 呼吸带输入 |
| 1 | `radar_60_clean` | 60 GHz clean 伪雷达 |
| 2 | `radar_60_noisy` | 60 GHz noisy 伪雷达 |
| 3 | `radar_77_clean` | 77 GHz clean 伪雷达 |
| 4 | `radar_77_noisy` | 77 GHz noisy 伪雷达 |

这样做的必要性：

- domain label 给模型一个“输入来自哪个域”的监督信号。
- 在 GRL 实验中，domain head 试图区分域；encoder 通过梯度反转学习让域难以区分，从而得到更 domain-invariant 的表征。
- 5 类标签把 clean belt 和不同雷达条件分开，方便分析模型是否只适配某一种模拟雷达。

## 5. 迁移学习方法

### 5.1 为什么需要迁移学习

迁移学习是指把一个任务或数据域中学到的知识迁移到另一个相关任务或数据域。这里源域和目标域是：

| 角色 | 数据 | 标签 |
| --- | --- | --- |
| 源域 | SHHS clean 呼吸带/PSG 数据 | 有睡眠阶段和 AHI |
| 目标域 | 伪毫米波雷达呼吸代理信号 | 沿用同一夜 SHHS 标签 |

直接从零训练目标域模型的问题是：

- 睡眠阶段和 AHI 的监督信号复杂，需要大量数据和稳定初始化。
- 目标域是模拟伪雷达，和原始 ResSleepNet 训练域有分布差异。
- 雷达噪声、体动、相位误差会改变波形形态。

迁移学习的必要性：

- 复用原始 ResSleepNet 对整夜呼吸节律和睡眠结构的表示能力。
- 通过自监督和监督微调，让模型逐步适应伪雷达输入。
- 在没有真实雷达标签时，最大化利用 SHHS 的 PSG 标签。

### 5.2 自监督预训练 SSL

`SSL` 是 self-supervised learning，自监督学习。它不直接使用人工标签，而是利用数据本身构造训练目标。

本实验使用 paired-view SSL：

- 对同一夜或同一片段，生成一个 clean belt view 和一个 pseudo-radar view。
- 这两个 view 来自同一段呼吸，因此应该学到相近表征。
- 不同样本或不同片段之间则作为对比学习中的负样本。

本实验的 chunk SSL 关键设置：

| 参数 | 值 |
| --- | ---: |
| epochs | 50 |
| batch size | 8 |
| chunk epochs | 16 |
| chunks per night | 8 |
| steps per epoch | 400 |
| val steps | 100 |
| learning rate | `1e-5` |
| temperature | `0.1` |
| alignment weight | `1.0` |
| reconstruction weight | `0.2` |
| mask probability | `0.15` |
| best validation loss | `0.235453` |

SSL 中的几个缩写和 loss：

- `InfoNCE`：contrastive learning 常用损失，让正样本对更近、负样本对更远。
- alignment loss：让 clean belt 和 pseudo-radar 的 epoch-level feature 对齐。
- reconstruction loss：让 radar feature 重建 clean belt 片段，提高表征保留呼吸结构的能力。

这样做的必要性：

- 不需要额外雷达标签，也能让 encoder 先见到 pseudo-radar 的形态。
- chunk 级训练降低显存压力，适合 RTX 3090 这类单卡训练。
- paired-view 训练把 clean 呼吸带和 pseudo-radar 连接起来，为后续 supervised transfer 提供更合适的初始化。

### 5.3 监督迁移训练

SSL 后，模型使用 pseudo-radar 输入进行监督训练。这里的监督标签仍来自 SHHS：

- sleep staging 使用 XML annotation 中的睡眠阶段。
- AHI 使用 metadata CSV 中的夜级 AHI/RDI。
- domain label 使用模拟器生成的 5 类 domain。

本实验 transfer 统一使用：

- `mode=radar`：训练输入使用在线生成的 pseudo-radar view。
- `batch_size=1`：整夜输入很长，full-night 训练使用小 batch 控制显存。
- `lr=1e-5`：低学习率微调，降低破坏预训练权重的风险。
- `clipnorm=1.0`：梯度裁剪，减少梯度爆炸风险。
- `ahi_weight=0.0`：本轮优化目标不直接使用 AHI loss，但仍记录 AHI 指标。
- `save_top_k=3`：保留 validation loss 最好的 3 个 checkpoint。
- `snapshot_every_epochs=5`：定期保存快照，方便补评估和回溯。

这样做的必要性：

- pseudo-radar 是在线随机生成的，每个 epoch 看到的 view 不完全一样，有助于增强鲁棒性。
- full-night 输入长度很大，batch size 1 是稳定优先的选择。
- AHI loss 暂不参与优化，可以先聚焦 sleep staging 的稳定迁移，同时仍用评估指标观察 AHI 是否保留。
- top-k checkpoint 避免只依赖最后一个 epoch，因为训练后期可能过拟合或 validation loss 回升。

### 5.4 GRL 和 domain-adversarial transfer

`GRL` 是 gradient reversal layer，梯度反转层。它在前向传播时不改变 feature，但在反向传播时把来自 domain classifier 的梯度乘以负数。

直观理解：

- domain head 想从 feature 中识别输入属于哪个 domain，例如 60 GHz clean 还是 77 GHz noisy。
- encoder 通过 GRL 收到反向梯度，被迫学习“让 domain head 更难分辨”的 feature。
- 如果成功，encoder 表征会更 domain-invariant，也就是更不依赖某个具体模拟雷达条件。

本实验的 GRL 设置：

```text
--use-gradient-reversal
--domain-weight 1e-4
--domain-head-float32
--domain-prob-clip-epsilon 0.0001
--clipnorm 1.0
```

这样做的必要性：

- 早期更大的 domain/adversarial 配置容易导致 domain loss 数值不稳定。
- `domain_weight=1e-4` 是保守小权重，目标是引入一点 domain-invariant 约束，而不是让 domain loss 主导训练。
- `domain_head_float32` 让 domain head 在混合精度训练中使用 float32，降低 softmax/CE 数值溢出风险。
- `domain-prob-clip-epsilon=0.0001` 避免 domain softmax 概率过接近 0 或 1 时交叉熵出现极端值。

## 6. 两个 full transfer 实验设计

### 6.1 Experiment A：no-domain baseline

路径：

```text
phase1_runs/phase1b_full/no_domain_baseline_20epoch/
```

目的：建立一个不使用 domain adversarial 的保守基线，用来判断 GRL 是否真的带来收益。

关键配置：

| 参数 | 值 |
| --- | --- |
| init weights | `phase1_runs/phase1b_full/ssl/sleepnet_ssl_best` |
| mode | `radar` |
| epochs | `20` |
| steps per epoch | `400` |
| val steps | `100` |
| batch size | `1` |
| learning rate | `1e-5` |
| AHI weight | `0.0` |
| domain weight | `0.0` |
| use GRL | `0` |
| clipnorm | `1.0` |
| radar views in evaluation | `16` |
| seed | `42` |

训练结果摘要：

| 项 | 值 |
| --- | ---: |
| trained epochs | 20 |
| best val epoch by training loss | 5 |
| best val loss | 0.460092 |
| last epoch | 20 |
| last val loss | 0.526653 |
| `nan_or_inf_sum` | 0 |
| sanitized rows | 0 |

评估状态：

- `eval_val_top_rank_1_epoch_005.json`、`eval_val_top_rank_2_epoch_007.json`、`eval_val_top_rank_3_epoch_006.json` 已生成。
- `validation_composite_selection.json` 已生成。
- `eval_report.json` 已生成。
- validation composite 选择 rank 1 / epoch 5，并对该 checkpoint 完成 frozen test。

no-domain top-k validation 候选：

| rank | epoch | val loss | radar acc | radar macro-F1 | kappa | AHI MAE | AHI RMSE | AHI corr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.460092 | 0.8267 | 0.8072 | 0.7468 | 4.8769 | 6.4487 | 0.9116 |
| 2 | 7 | 0.465690 | 0.8240 | 0.8055 | 0.7440 | 4.5743 | 6.2355 | 0.9143 |
| 3 | 6 | 0.467570 | 0.8197 | 0.8027 | 0.7393 | 4.6865 | 6.3682 | 0.9117 |

虽然 rank 2 / epoch 7 的 AHI MAE 更低，但 rank 1 / epoch 5 的 macro-F1 和 kappa 更高。由于预先声明的 checkpoint 选择规则优先看睡眠分期质量，所以最终选择 epoch 5 是合理的，不能因为 test 或单个 AHI 指标再回头改选。

### 6.2 Experiment B：GRL w1e-4 float32

路径：

```text
phase1_runs/phase1b_full/grl_w1e4_float32/
```

目的：在 full-scale 设置下验证一个保守的 domain-adversarial 配置，测试 GRL 是否能保持或改善 pseudo-radar 睡眠分期和 AHI 估计。

关键配置：

| 参数 | 值 |
| --- | --- |
| init weights | `phase1_runs/phase1b_full/ssl/sleepnet_ssl_best` |
| mode | `radar` |
| epochs | `60` |
| steps per epoch | `400` |
| val steps | `100` |
| batch size | `1` |
| learning rate | `1e-5` |
| AHI weight | `0.0` |
| domain weight | `1e-4` |
| use GRL | `1` |
| domain head float32 | `1` |
| domain prob clip epsilon | `0.0001` |
| clipnorm | `1.0` |
| radar views in evaluation | `16` |
| seed | `42` |

训练结果摘要：

| 项 | 值 |
| --- | ---: |
| trained epochs | 60 |
| best val epoch by training loss | 5 |
| best val loss | 0.461865 |
| selected epoch | 5 |
| selected rank | 1 |
| last epoch | 60 |
| last val loss | 0.647546 |
| `nan_or_inf_sum` | 0 |
| sanitized rows | 0 |

validation checkpoint 选择规则：

```text
macro-F1 降序 -> kappa 降序 -> AHI MAE 升序 -> val loss 升序
```

这样做的必要性：

- 不能用 test split 选择 checkpoint，否则 test 结果会被间接调参污染。
- macro-F1 和 kappa 比 accuracy 更能反映多类别睡眠分期质量。
- AHI MAE 作为次级指标，确保模型没有牺牲呼吸事件相关信息。
- val loss 只作为最后 tie-breaker，避免单纯追求 loss 而忽略实际评估指标。

GRL top-k validation 候选：

| rank | epoch | val loss | radar acc | radar macro-F1 | kappa | AHI MAE | AHI RMSE | AHI corr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0.461865 | 0.8263 | 0.8069 | 0.7463 | 4.8717 | 6.4452 | 0.9113 |
| 2 | 7 | 0.467706 | 0.8238 | 0.8054 | 0.7438 | 4.5959 | 6.2560 | 0.9136 |
| 3 | 6 | 0.468523 | 0.8197 | 0.8027 | 0.7392 | 4.7153 | 6.3894 | 0.9113 |

按照 validation composite，最终选择 rank 1 / epoch 5，并且只对这个 checkpoint 做 frozen test。

## 7. 当前可用实验结果

### 7.1 Full data 与 SSL 结果

| 项 | 值 |
| --- | ---: |
| total nights | 8444 |
| train nights | 6780 |
| val nights | 833 |
| test nights | 831 |
| preprocess_ok nights | 8444 |
| SSL epochs | 50 |
| SSL best val loss | 0.235453 |

### 7.2 Transfer 训练稳定性

| run | epochs | best epoch | best val loss | last val loss | domain weight | GRL | domain head float32 | nan/inf rows | sanitized rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_domain_baseline_20epoch` | 20 | 5 | 0.460092 | 0.526653 | 0.0 | 0 | 0 | 0 | 0 |
| `grl_w1e4_float32` | 60 | 5 | 0.461865 | 0.647546 | 0.0001 | 1 | 1 | 0 | 0 |

可以看到，两组 transfer 训练都没有记录 NaN/Inf，也没有触发 sanitize。GRL 训练到 60 epoch 后 validation loss 明显高于 best epoch，说明后期可能出现过拟合或 domain-adversarial 约束下的退化；因此使用 validation-selected epoch 5，而不是 last epoch。

### 7.3 Validation 指标对比

两个 run 都按同一 validation composite 选择 checkpoint。下表比较各自 selected checkpoint 的 validation 指标；两者最终都选择 epoch 5。

| 指标 | no-domain val rank-1 | GRL val selected |
| --- | ---: | ---: |
| n_nights | 833 | 833 |
| radar_views | 16 | 16 |
| radar sleep accuracy | 0.8267 | 0.8263 |
| radar sleep macro-F1 | 0.8072 | 0.8069 |
| radar sleep kappa | 0.7468 | 0.7463 |
| radar AHI MAE | 4.8769 | 4.8717 |
| radar AHI RMSE | 6.4487 | 6.4452 |
| radar AHI corr | 0.9116 | 0.9113 |
| mean prediction probability std | 0.0559 | 0.0557 |
| mean breath-rate abs error | 1.5907 bpm | 1.5907 bpm |

Validation 上两者几乎重合：no-domain 的 sleep macro-F1 和 kappa 略高，GRL 的 prediction probability std 略低，AHI MAE/RMSE 差异也很小。这个阶段不能说 GRL 在 validation 上有明确收益。

### 7.4 Frozen test 指标对比

两个 selected checkpoint 都完成了 frozen test。测试集为 831 夜，每夜使用 16 个 pseudo-radar views，并对多视图预测概率取平均。

| 指标 | no-domain test | GRL test | GRL - no-domain | 解读 |
| --- | ---: | ---: | ---: | --- |
| radar sleep accuracy | 0.8272 | 0.8268 | -0.0004 | no-domain 略高 |
| radar sleep macro-F1 | 0.8106 | 0.8103 | -0.0003 | no-domain 略高 |
| radar sleep kappa | 0.7487 | 0.7483 | -0.0004 | no-domain 略高 |
| radar AHI MAE | 4.8995 | 4.8832 | -0.0164 | GRL 略低，差异极小 |
| radar AHI RMSE | 6.8918 | 6.8715 | -0.0204 | GRL 略低，差异极小 |
| radar AHI corr | 0.9029 | 0.9030 | +0.0002 | 基本相同 |
| mean prediction probability std | 0.0559 | 0.0557 | -0.0002 | GRL 略稳定，差异极小 |
| mean breath-rate abs error | 1.5619 bpm | 1.5619 bpm | 0.0000 | 完全相同 |

结论：两个模型在 test split 上几乎等价。no-domain 在睡眠分期主指标上略好；GRL 在 AHI 误差和多视图概率稳定性上略好，但差异远小于一个明确工程收益所需的幅度。考虑到 no-domain 更简单、训练更短、没有 adversarial 分支，它应该作为当前 full-scale 主基线。

### 7.5 Clean belt test 对比

评估脚本也会把同一个 selected checkpoint 用 clean belt 输入跑一遍，用来观察灾难性遗忘和 clean/radar 一致性。

| 指标 | no-domain clean test | GRL clean test | GRL - no-domain |
| --- | ---: | ---: | ---: |
| clean sleep accuracy | 0.8141 | 0.8138 | -0.0003 |
| clean sleep macro-F1 | 0.8014 | 0.8012 | -0.0002 |
| clean sleep kappa | 0.7332 | 0.7329 | -0.0003 |
| clean AHI MAE | 5.4470 | 5.4543 | +0.0073 |
| clean AHI RMSE | 7.4982 | 7.5056 | +0.0074 |
| clean AHI corr | 0.8923 | 0.8922 | -0.0001 |

两个 run 的 clean belt 指标也几乎相同，说明 GRL 没有明显缓解或加重 clean 输入上的退化。pseudo-radar 多视图指标高于 clean belt 指标，不能解读为真实雷达一定优于呼吸带；更合理的解释是 pseudo-radar evaluation 使用 16 个随机 view 做平均，带来了一定集成效应。

### 7.6 Confusion matrix 对比

行是真实标签，列是预测标签，类别顺序为 `Wake`、`Light`、`Deep`、`REM`。

no-domain test confusion matrix：

| true \ pred | Wake | Light | Deep | REM |
| --- | ---: | ---: | ---: | ---: |
| Wake | 230733 | 28022 | 1342 | 5981 |
| Light | 18051 | 310991 | 32913 | 21219 |
| Deep | 801 | 30323 | 74253 | 1023 |
| REM | 1810 | 9672 | 545 | 110007 |

GRL test confusion matrix：

| true \ pred | Wake | Light | Deep | REM |
| --- | ---: | ---: | ---: | ---: |
| Wake | 231120 | 27709 | 1323 | 5926 |
| Light | 18411 | 310046 | 33333 | 21384 |
| Deep | 841 | 30058 | 74452 | 1049 |
| REM | 1926 | 9500 | 553 | 110055 |

从混淆矩阵可以读到：

- 两个 run 的错误模式高度一致。
- `Wake` 和 `REM` 的识别相对清楚。
- `Light` 与 `Deep` 之间仍有明显混淆，尤其是真实 `Light` 被预测为 `Deep`，以及真实 `Deep` 被预测为 `Light`。
- 这符合睡眠分期中的常见难点：浅睡和深睡在只依赖呼吸代理信号时可分性有限，因为完整 PSG 通常还依赖 EEG/EOG/EMG 等信号。

## 8. 指标解释

### 8.1 Sleep staging 指标

| 指标 | 全称 | 解释 | 为什么需要 |
| --- | --- | --- | --- |
| accuracy | accuracy | 所有有效 epoch 中预测正确的比例 | 直观反映总体正确率 |
| macro-F1 | macro averaged F1-score | 对每个类别分别算 F1 后取平均 | 避免大类主导结果，更关注少数类 |
| Cohen kappa | Cohen's kappa | 扣除随机一致性后的分类一致性 | 睡眠分期类别不均衡时比 accuracy 更稳 |
| confusion matrix | confusion matrix | 每个真实类别被预测到各类别的数量 | 观察模型具体混淆在哪里 |

`F1` 是 precision 和 recall 的调和平均。`macro-F1` 不按类别样本数加权，因此如果模型只在大类上表现好、在小类上表现差，macro-F1 会更敏感。

`kappa` 的直觉是：模型和真实标签一致的程度，比随机猜测高多少。它常用于睡眠分期评估，因为 sleep stage 分布通常不均衡。

### 8.2 AHI 指标

| 指标 | 全称 | 解释 | 越大/越小 |
| --- | --- | --- | --- |
| MAE | mean absolute error | 预测 AHI 与真实 AHI 的平均绝对误差 | 越小越好 |
| RMSE | root mean squared error | 均方根误差，对大错误更敏感 | 越小越好 |
| corr | correlation | 预测 AHI 与真实 AHI 的相关系数 | 越接近 1 越好 |

为什么同时看三者：

- MAE 反映平均误差，易解释。
- RMSE 对严重误差更敏感，能暴露少数夜晚的预测崩坏。
- corr 反映排序关系，如果 corr 高，说明模型能较好地区分 AHI 高低趋势。

### 8.3 多视图一致性与呼吸频率 QC

| 指标 | 解释 | 为什么需要 |
| --- | --- | --- |
| `mean_prediction_probability_std` | 同一夜 16 个 pseudo-radar view 的预测概率标准差均值 | 衡量模型对 simulator 随机扰动是否稳定 |
| `mean_breath_rate_abs_error_bpm` | clean 呼吸带和 pseudo-radar 主呼吸频率的平均绝对差，单位 bpm | 检查 simulator 是否保留生理合理呼吸频率 |

`bpm` 是 breaths per minute，每分钟呼吸次数。当前 no-domain 和 GRL test 的 breath-rate abs error 都是 `1.5619 bpm`，说明伪雷达生成后的主呼吸频率与 clean 呼吸带较接近。

## 9. 当前结论

基于目前两个 full run 的完整 validation/test 结果，可以得到以下结论：

1. Full-scale 数据链路已经打通。8444 夜 SHHS 样本完成 manifest 和 clean cache，训练、validation、test split 清晰。
2. 伪雷达数据形式符合 Phase 1 目标：它是解调后的一维呼吸代理信号，而不是原始雷达 I/Q 或 radar cube。
3. Chunk SSL 可稳定完成 50 epoch，并产生可用于 transfer 的 `sleepnet_ssl_best`。
4. no-domain baseline 和 GRL w1e-4 float32 都训练稳定，没有 NaN/Inf，也没有 sanitize rows。
5. no-domain frozen test 达到：
   - sleep accuracy `0.8272`
   - macro-F1 `0.8106`
   - kappa `0.7487`
   - AHI MAE `4.8995`
   - AHI corr `0.9029`
6. GRL frozen test 达到：
   - sleep accuracy `0.8268`
   - macro-F1 `0.8103`
   - kappa `0.7483`
   - AHI MAE `4.8832`
   - AHI corr `0.9030`
7. 两个 run 的 test 差异非常小。no-domain 在 sleep accuracy、macro-F1、kappa 上略高；GRL 在 AHI MAE/RMSE、AHI corr 和 prediction probability std 上略好，但收益极小。
8. 当前不能宣称 GRL 明显优于 no-domain。若以睡眠分期为主目标，no-domain 是更好的默认选择；若以 AHI 和多视图稳定性为次要目标，GRL 只有极弱的正向信号。
9. GRL 训练后期 validation loss 回升明显，说明 checkpoint 选择必须坚持 validation-selected，而不是使用 last checkpoint。

总体评价：这批结果对 Phase 1 是好的。它证明 full-scale SHHS -> pseudo-radar 迁移流程能稳定跑通，并且 test split 的 sleep macro-F1 约 `0.81`、kappa 约 `0.75`、AHI corr 约 `0.90`，说明伪雷达一维呼吸代理信号确实保留了可用于睡眠监测的有效信息。但从模型选择角度看，GRL 没有带来足够明确的收益，当前最稳妥的主结果应报告 no-domain baseline，并把 GRL 作为“保守 domain-adversarial 尝试，效果与 baseline 基本持平”。

## 10. 当前限制

这份草稿需要特别注意以下限制：

- GRL test 结果来自 pseudo-radar simulation，不等于真实毫米波雷达硬件数据上的结果。
- AHI loss 在 transfer 中设置为 `ahi_weight=0.0`，说明 AHI 指标是被动评估结果，不是本轮优化直接压低的目标。
- 伪雷达多视图平均可能带来集成效应，因此 radar 指标略优于 clean 指标时不能过度解读。
- 当前只有单 seed full run。no-domain 与 GRL 的差异在千分位量级，若要声称某个配置统计显著更好，需要重复 seed 或 bootstrap 置信区间。
- 当前评估仍基于模拟 pseudo-radar。真实雷达数据的传感器噪声、人体姿态、多人/环境反射、距离 bin 跟踪失败等问题可能比模拟器更复杂。
- `ahi_weight=0.0` 让 AHI 任务没有直接参与优化。当前 AHI 指标不错，但如果后续目标强调睡眠呼吸障碍筛查，仍需要专门探索 AHI loss 或多任务权重。

## 11. 是否需要补充实验或优化重跑

当前不建议立刻做大规模优化重跑，原因是：

- 两个 full run 已经稳定完成，主指标达到可用水平。
- no-domain 与 GRL 的差异极小，继续围绕 `domain_weight=1e-4` 重跑大概率不会带来决定性提升。
- no-domain 更简单、训练更短、风险更低，已经是一个强 baseline。
- GRL 的额外复杂度目前没有换来明确睡眠分期收益。

建议优先做轻量补充分析，而不是马上重训：

1. 做 paired bootstrap 或 per-night bootstrap，给 no-domain vs GRL 的 test 指标差异加 95% confidence interval。重点看 macro-F1、kappa、AHI MAE。
2. 汇总 per-stage precision/recall/F1，确认主要瓶颈是否集中在 `Light` 和 `Deep`。
3. 对 AHI 按严重程度分层，例如 normal/mild/moderate/severe，检查 MAE 是否集中在高 AHI 人群。
4. 画 no-domain 与 GRL 的 AHI scatter、Bland-Altman 或误差分布，判断 AHI 略微差异是否有实际意义。
5. 检查 16 个 radar views 的预测方差分布，找出最不稳定的夜晚，回看 simulator 参数和呼吸频谱。

只有在以下目标明确时，才建议补充训练实验：

- 如果目标是提升 AHI：可以做 `ahi_weight > 0` 的小规模 sweep，例如 `1e-4`、`5e-4`、`1e-3`，但必须同时监控 sleep macro-F1 是否下降。
- 如果目标是证明 domain-adversarial 有用：需要多 seed GRL/no-domain 对照，或在更强 domain shift 设置下评估；单次 full run 不能支撑强结论。
- 如果目标是提升真实雷达泛化：应优先接入少量真实雷达无标签或有标签样本做外部验证，而不是只继续调 pseudo-radar simulator。
- 如果目标是提升 sleep staging：优先分析 `Light`/`Deep` 混淆，再考虑类别权重、loss、或 simulator 中与睡眠阶段相关的频谱/幅度扰动，而不是盲目延长 epoch。

当前推荐的结果报告策略：

- 主结果：报告 `no_domain_baseline_20epoch`，因为它在 sleep staging test 主指标上略优且实现最简单。
- 辅助结果：报告 `grl_w1e4_float32`，说明保守 GRL 配置数值稳定，但没有相对 baseline 的明确收益。
- 结论措辞：Phase 1 full-scale pseudo-radar transfer 可行；GRL 是否必要尚无证据支持。

## 12. 复现实验结果的关键文件

当前文档引用的主要文件：

| 文件 | 用途 |
| --- | --- |
| `phase1_cache/phase1b_full_cache_manifest.csv` | full cache 规模、split、preprocess 状态 |
| `phase1_runs/phase1b_full/ssl_log.csv` | SSL 训练和 validation loss |
| `phase1_runs/phase1b_full/no_domain_baseline_20epoch/train_log.csv` | no-domain transfer 训练日志 |
| `phase1_runs/phase1b_full/no_domain_baseline_20epoch/validation_composite_selection.json` | no-domain validation checkpoint 选择 |
| `phase1_runs/phase1b_full/no_domain_baseline_20epoch/eval_report.json` | no-domain frozen test 结果 |
| `phase1_runs/phase1b_full/no_domain_baseline_20epoch/post_eval_manual.log` | no-domain post-eval 日志 |
| `phase1_runs/phase1b_full/grl_w1e4_float32/train_log.csv` | GRL transfer 训练日志 |
| `phase1_runs/phase1b_full/grl_w1e4_float32/validation_composite_selection.json` | GRL validation checkpoint 选择 |
| `phase1_runs/phase1b_full/grl_w1e4_float32/eval_report.json` | GRL frozen test 结果 |

## 13. 缩写表

| 缩写 | 全称 | 本文含义 |
| --- | --- | --- |
| SHHS | Sleep Heart Health Study | 本实验使用的公开睡眠数据集 |
| PSG | polysomnography | 多导睡眠监测 |
| EDF | European Data Format | 存放睡眠生理信号的文件格式 |
| XML | Extensible Markup Language | 存放睡眠分期 annotation 的标注文件格式 |
| AHI | apnea-hypopnea index | 呼吸暂停低通气指数 |
| RDI | respiratory disturbance index | 呼吸紊乱指数 |
| SSL | self-supervised learning | 自监督学习 |
| GRL | gradient reversal layer | 梯度反转层 |
| I/Q | in-phase / quadrature | 雷达复基带的同相/正交分量 |
| SNR | signal-to-noise ratio | 信噪比 |
| MAE | mean absolute error | 平均绝对误差 |
| RMSE | root mean squared error | 均方根误差 |
| F1 | F1-score | precision 和 recall 的调和平均 |
| macro-F1 | macro averaged F1-score | 各类别 F1 的算术平均 |
| kappa | Cohen's kappa | 扣除随机一致性后的分类一致性 |
| bpm | breaths per minute | 每分钟呼吸次数 |
