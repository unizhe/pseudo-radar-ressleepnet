# Phase 1 Skills Document: SHHS ResSleepNet 到 mmWave 雷达模态迁移

## 项目基线
已阅读当前项目。`Sleep_NET` 当前固定输入整夜 1D 信号 `[batch, 1200*1024, 1]`，即 1200 个 30 秒 epoch、每 epoch 1024 点；输出为 4 类睡眠分期、AHI 回归、domain 分类。SHHS EDF 中可用呼吸相关通道包括 `THOR RES`、`ABDO RES`、`AIRFLOW`、`New Air`，采样率多为 10 Hz。第一阶段默认不改模型主输入接口，而是把 SHHS 呼吸带转换成“雷达解调后的 1D 呼吸位移/相位代理信号”。

## 1. SHHS 数据理解与样本构建能力
### 1.1 Task
从 SHHS EDF、XML annotation、CSV metadata 中构建训练样本清单。

### 1.2 Subtask
按受试者级别划分 train/val/test；读取 `THOR RES`、`ABDO RES`，可选 `AIRFLOW/New Air`；解析 30 秒睡眠标签与 AHI/RDI 相关指标。

### 1.3 Expected input/output
输入：`data/polysomnography/edfs/*`、`annotations-events-*`、`datasets/*.csv`。  
输出：每夜样本索引、有效 epoch mask、4 类标签、AHI、可用通道质量标记。

### 1.4 Notes / optimizations
必须按 subject split，避免同一人泄漏。SHHS 原始睡眠标签需统一映射为 `Wake/Light/Deep/REM`：建议 `0->Wake, 1/2->Light, 3/4->Deep, 5->REM`。先记录不确定标签和缺失片段，不直接丢弃整夜数据。

## 2. 呼吸带预处理能力
### 2.1 Task
把 SHHS 10 Hz 呼吸信号转换为 ResSleepNet 兼容格式。

### 2.2 Subtask
去趋势、带通滤波、异常值截断、重采样到 `1024/30 = 34.13 Hz`，按 30 秒切 epoch，补齐或截断到 1200 epoch。

### 2.3 Expected input/output
输入：原始胸带/腹带/气流序列。  
输出：`[1228800, 1]` 的 clean respiratory latent signal、`[1200, 1]` 的 `is_data`。

### 2.4 Notes / optimizations
不要依赖绝对幅值，因为呼吸带幅值不是物理位移。使用 per-night robust normalization，同时保留呼吸节律、暂停、低通趋势等对睡眠分期有用的信息。

## 3. 雷达信号模拟能力
### 3.1 Task
从呼吸带 latent signal 生成伪 mmWave 雷达呼吸信号。

### 3.2 Subtask
将归一化呼吸带映射为胸壁位移 `x(t)`，再用 `phase = 4πx(t)/λ` 构造雷达相位；模拟 60/77 GHz 波长混合、I/Q imbalance、DC clutter、multipath、AWGN、colored noise、motion spikes、dropout、range-bin leakage、相位 wrapping 与解调误差。

### 3.3 Expected input/output
输入：clean respiratory latent signal、随机 simulator 参数。  
输出：训练主输入为 `[1228800, 1]` 的 radar-like respiratory waveform；可选保存 I/Q 或 simulator metadata 仅用于诊断。

### 3.4 Notes / optimizations
第一阶段训练目标应使用“雷达解调后的 1D 呼吸代理信号”，因为当前 demo 已以 `signal_radar` 形式跑通。原始 I/Q 建模可作为扩展，但不作为 Phase 1 主路径，避免同时改变模态和网络接口。

## 4. 模态差异处理能力
### 4.1 Task
让模型看到足够宽的雷达域变化，而不是过拟合单一模拟器。

### 4.2 Subtask
对幅值、呼吸频率、SNR、相位偏移、姿态变化、基线漂移、运动伪影、采样抖动进行 domain randomization。

### 4.3 Expected input/output
输入：同一 SHHS 呼吸 latent。  
输出：多视图 pseudo-radar 样本，以及 simulator domain label。

### 4.4 Notes / optimizations
雷达信号与呼吸带最大差异不是睡眠标签，而是观测函数和噪声。训练应保留同一夜的睡眠标签，但增强输入观测域，使 encoder 学到对幅值和硬件参数不敏感的表示。

## 5. 自监督预训练能力
### 5.1 Task
在无真实雷达标签的条件下学习跨模态共享表示。

### 5.2 Subtask
使用 paired-view SSL：同一 epoch/night 的 belt view 与 pseudo-radar view 为正样本；不同受试者或远距离时间片为负样本。并加入 masked reconstruction、denoising、temporal consistency 任务。

### 5.3 Expected input/output
输入：clean belt view、pseudo-radar view、epoch/time index。  
输出：初始化后的 encoder 权重、projection head、重建质量指标、embedding alignment 指标。

### 5.4 Notes / optimizations
推荐先做 epoch/chunk 级 SSL，再做整夜级 temporal fine-tuning。这样能降低 RTX 3090 显存压力，同时不丢掉 ResSleepNet 对整夜 1200 epoch 序列建模的能力。

## 6. 迁移学习训练能力
### 6.1 Task
把 SHHS 监督知识迁移到 pseudo-radar 输入上。

### 6.2 Subtask
从现有 SHHS checkpoint 初始化；先冻结 sleep/AHI heads，训练输入特征层和共享 encoder 的 SSL heads；再用 pseudo-radar + SHHS 标签做 supervised fine-tune；最后低学习率全模型微调。

### 6.3 Expected input/output
输入：预训练 SHHS 权重、pseudo-radar 样本、SHHS 标签。  
输出：适配 radar-like 输入的 ResSleepNet checkpoint。

### 6.4 Notes / optimizations
标签来自原 SHHS 夜间 PSG，不是雷达伪标签。关键是让输入域变成 radar-like，同时保持 sleep/AHI 监督目标不变。domain head 可复用为 simulator-domain adversarial head，但建议后续实现时显式使用 gradient reversal，避免 loss 符号不清晰。

## 7. 评估与质量控制能力
### 7.1 Task
在没有真实雷达标签时建立可判断 Phase 1 是否有效的验收标准。

### 7.2 Subtask
评估 source SHHS 保持能力、pseudo-radar 分期性能、AHI 回归稳定性、embedding 跨视图检索、呼吸频谱一致性、不同 simulator 参数下预测方差。

### 7.3 Expected input/output
输入：held-out SHHS、held-out pseudo-radar、多 simulator views。  
输出：sleep macro-F1/kappa、AHI MAE/RMSE/correlation、PSD/breath-rate 统计、view consistency report。

### 7.4 Notes / optimizations
没有真实 radar label 时，不应只看训练 loss。必须看模型在不同模拟强度下的预测稳定性，以及是否还能保持 SHHS clean input 性能，避免灾难性遗忘。

## 8. RTX 3090 资源优化能力
### 8.1 Task
在 24 GB 显存内高效训练，不明显牺牲性能。

### 8.2 Subtask
保留 mixed precision；EDF 预处理后缓存为数组/TFRecord；训练时在线采样 simulator 参数；整夜训练使用小 batch + gradient accumulation；SSL 阶段优先 chunk/epoch batch；全夜 fine-tune 再恢复 1200 epoch 输入。

### 8.3 Expected input/output
输入：预处理缓存、训练配置。  
输出：稳定训练流程、显存峰值记录、可复现实验日志。

### 8.4 Notes / optimizations
不要在训练循环中直接读 EDF。伪雷达样本不必全部预生成，建议缓存 clean latent，在线生成多样 pseudo-radar view，节省磁盘并提升泛化。

## Assumptions
- Phase 1 不改 ResSleepNet 主干输入长度，仍使用 `[1200*1024, 1]`。
- 目标 radar 表示是已解调的一维呼吸代理信号，不是原始 range-Doppler 或 I/Q cube。
- 无真实有标签雷达数据；若有少量无标签真实雷达，可只用于分布诊断和 SSL/domain alignment，不用于监督评估。
- 第一阶段产物是数据规范、模拟器规范、SSL/迁移训练规范、评估规范；暂不写代码。
