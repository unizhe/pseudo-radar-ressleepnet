# Phase 2 Skills Document: Real mmWave Radar Adaptation for ResSleepNet

## Project Baseline

Phase 1 is complete. The current validated path can build SHHS respiratory
caches, generate online pseudo-mmWave respiratory views, run chunk SSL smoke
training, run supervised pseudo-radar transfer smoke training, evaluate a
checkpoint, and pass strict RTX 3090 acceptance.

Phase 2 starts from the Phase 1 artifacts and moves from pseudo-radar to real
mmWave radar data. Unless explicitly changed in a later task, the main model
contract remains the Phase 1 contract:

- Input: `[batch, 1228800, 1]`
- Sleep staging output: `[batch, 1200, 4]`
- AHI output: `[batch, 1]`
- Domain output: `[batch, 5]` or an explicitly versioned Phase 2 extension

The default Phase 2 target remains a demodulated one-dimensional respiratory
proxy derived from radar, not raw range-Doppler cubes or multi-antenna tensors.
Raw I/Q and range-bin data may be used to produce or diagnose the 1D proxy, but
they should not silently change the model input contract.

## 1. Phase 1 Artifact Handoff

### 1.1 Task
Identify the exact Phase 1 artifacts that Phase 2 will consume.

### 1.2 Subtask
- Select the Phase 1 checkpoint to initialize Phase 2:
  - `pretrained_model/best_model/best_model`
  - `phase1_runs/ssl_chunk_pretrain/sleepnet_ssl_best`
  - `phase1_runs/transfer/sleepnet_transfer_best`
- Record the manifest/cache/evaluation report used to validate the checkpoint.
- Freeze the Phase 1 acceptance report path and command-line arguments.
- Confirm TensorFlow GPU visibility in the same shell used for Phase 2.

### 1.3 Expected input/output
Input:
- Phase 1 checkpoint prefix
- Phase 1 cache manifest
- Phase 1 final acceptance report

Output:
- Phase 2 run config that records source checkpoint, code revision, data roots,
  GPU id, and expected model contract.

### 1.4 Notes / optimizations
Do not begin real-radar training until the selected Phase 1 checkpoint can be
loaded and evaluated with the Phase 1 acceptance cache.

## 2. Real Radar Data Inventory

### 2.1 Task
Create a structured inventory of available real mmWave radar recordings.

### 2.2 Subtask
- Identify recording sites, devices, radar frequency, firmware/config version,
  range-bin settings, frame rate, chirp configuration, and antenna layout.
- Determine whether the source is:
  - raw I/Q
  - range-bin complex time series
  - phase/displacement waveform
  - already demodulated respiratory proxy
- Identify paired PSG, oximetry, sleep-stage labels, AHI labels, lights-off/on,
  and clock synchronization metadata.
- Track subject/session/device splits to prevent leakage.

### 2.3 Expected input/output
Input:
- Real radar files and metadata
- Optional PSG annotations
- Optional clinical reports

Output:
- `phase2_real_manifest.csv`
- Per-recording fields:
  - `subject_id`
  - `session_id`
  - `site`
  - `device_id`
  - `radar_format`
  - `radar_path`
  - `label_path`
  - `start_time`
  - `duration_sec`
  - `sample_rate`
  - `has_sleep_labels`
  - `has_ahi`
  - `split`

### 2.4 Notes / optimizations
Subject-level split is mandatory. If the same subject appears across nights,
all nights must stay in the same split unless an explicit longitudinal
evaluation is being designed.

## 3. Real Radar Signal Preprocessing

### 3.1 Task
Convert real radar recordings into the Phase 1 compatible one-dimensional
respiratory proxy.

### 3.2 Subtask
- For raw I/Q or range-bin complex data:
  - select stable range bins
  - remove static clutter
  - unwrap phase
  - convert phase to displacement-like respiratory proxy
  - reject segments with severe body motion
- For already demodulated waveform:
  - validate sampling rate
  - remove DC drift and impulse artifacts
  - normalize robustly
- Resample to `1024/30 = 34.13 Hz`.
- Segment into 30-second epochs.
- Pad/truncate to 1200 epochs.
- Produce data-quality masks.

### 3.3 Expected input/output
Input:
- Real radar recording
- Device metadata

Output cache fields:
- `signal_radar_real`: `[1228800, 1]`
- `is_data`: `[1200, 1]`
- `radar_quality`: `[1200, 1]`
- optional `sleep_label`: `[1200, 4]`
- optional `sleep_label_int`: `[1200, 1]`
- optional `AHI`: `[1, 1]`
- `domain_label`
- `metadata`

### 3.4 Notes / optimizations
The preprocessing should preserve respiratory rhythm, apnea-like pauses, and
gross sleep-related movement patterns, while avoiding over-filtering that makes
real radar look artificially like the pseudo-radar simulator.

## 4. Synchronization and Label Alignment

### 4.1 Task
Align radar time series with PSG labels or clinical endpoints when labels are
available.

### 4.2 Subtask
- Resolve clock offset between radar and PSG.
- Align lights-off/lights-on windows.
- Validate 30-second epoch boundaries.
- Track missing and uncertain labels.
- Store alignment confidence per recording.

### 4.3 Expected input/output
Input:
- Radar timestamp stream
- PSG annotation timestamp stream
- optional manually verified offset

Output:
- aligned per-night cache
- alignment metadata:
  - `clock_offset_sec`
  - `alignment_method`
  - `alignment_confidence`
  - `valid_label_epochs`

### 4.4 Notes / optimizations
If alignment uncertainty exceeds one epoch, the sample should not be used for
supervised sleep-stage training until reviewed.

## 5. Real-vs-Pseudo Domain Diagnostics

### 5.1 Task
Quantify the distribution gap between pseudo-radar and real radar before
training on real data.

### 5.2 Subtask
- Compare amplitude statistics, PSD, dominant breath rate, respiratory band
  energy, motion artifact rate, dropout rate, and epoch-level quality masks.
- Compare embeddings from Phase 1 checkpoints for:
  - clean SHHS belt
  - pseudo-radar
  - real radar
- Evaluate whether real radar falls inside the simulator domain range.

### 5.3 Expected input/output
Input:
- Phase 1 cache
- Phase 2 real radar cache
- Phase 1 checkpoint

Output:
- `phase2_domain_diagnostics.json`
- plots/tables for PSD, embedding UMAP/t-SNE, quality histograms, and domain
  classifier confusion.

### 5.4 Notes / optimizations
Do not tune the simulator blindly. First identify whether the real radar gap is
caused by frequency response, motion artifacts, range-bin selection, posture,
device-specific noise, or alignment issues.

## 6. Real Radar Self-Supervised Adaptation

### 6.1 Task
Adapt the Phase 1 encoder to real radar without requiring full real labels.

### 6.2 Subtask
- Build real-radar-only SSL views:
  - weak augmentation view
  - strong augmentation view
- Build pseudo-to-real alignment batches:
  - pseudo-radar SHHS chunks
  - real-radar chunks
- Use chunk-level training first for GPU safety.
- Add losses as needed:
  - contrastive loss
  - temporal consistency
  - masked reconstruction
  - domain adversarial loss
  - teacher-student consistency

### 6.3 Expected input/output
Input:
- Phase 1 SSL or transfer checkpoint
- real radar cache manifest
- optional pseudo-radar cache manifest

Output:
- `phase2_real_ssl_best`
- `phase2_real_ssl_last`
- logs for SSL loss, alignment loss, reconstruction loss, domain loss, and
  validation diagnostics.

### 6.4 Notes / optimizations
Real-radar SSL must not use PSG labels unless the run is explicitly marked as
supervised or semi-supervised. Keep unsupervised adaptation and supervised
fine-tuning as separate experiment modes.

## 7. Supervised or Semi-Supervised Real Radar Fine-Tuning

### 7.1 Task
Use available real radar labels to fine-tune sleep staging and AHI prediction.

### 7.2 Subtask
- If full PSG labels exist:
  - train sleep staging with real labels
  - train AHI regression with real labels
- If only AHI exists:
  - train AHI head and regularize sleep head with pseudo/teacher consistency
- If labels are sparse:
  - use masked supervised loss
  - avoid treating unlabeled epochs as Wake
- Compare initialization from:
  - original SHHS checkpoint
  - Phase 1 pseudo-radar transfer checkpoint
  - Phase 2 real SSL checkpoint

### 7.3 Expected input/output
Input:
- real radar cache
- label metadata
- selected initialization checkpoint

Output:
- `phase2_real_transfer_best`
- `phase2_real_transfer_last`
- per-epoch train/val logs for sleep loss, AHI loss, domain loss, sleep
  accuracy, macro-F1, AHI MAE/RMSE.

### 7.4 Notes / optimizations
If real labels are limited, freeze more of the encoder at first and prioritize
calibration of normalization/domain layers before full fine-tuning.

## 8. Real Radar Evaluation

### 8.1 Task
Establish Phase 2 evaluation metrics that reflect real radar usefulness.

### 8.2 Subtask
- For labeled real radar:
  - sleep accuracy
  - macro-F1
  - Cohen kappa
  - confusion matrix
  - AHI MAE/RMSE/correlation
  - AHI severity-class accuracy
- For unlabeled real radar:
  - prediction stability across augmentations
  - respiratory-rate plausibility
  - signal quality vs prediction confidence
  - embedding drift vs Phase 1 pseudo-radar
- Compare clean SHHS/pseudo-radar retention to detect forgetting.

### 8.3 Expected input/output
Input:
- real radar test split
- Phase 1 held-out cache
- Phase 2 checkpoint

Output:
- `phase2_eval_report.json`
- confusion matrix if labels exist
- AHI error metrics if AHI exists
- real-radar QC diagnostics

### 8.4 Notes / optimizations
If no real labels exist, Phase 2 cannot claim supervised performance. It can
only claim real-radar compatibility, stability, and domain alignment.

## 9. Device and Site Robustness

### 9.1 Task
Ensure the model is not overfitting one radar device, one room, or one site.

### 9.2 Subtask
- Build leave-device-out and leave-site-out evaluations where possible.
- Track metrics by device, site, subject posture, and recording quality.
- Evaluate repeated nights from the same subject separately from unseen-subject
  generalization.

### 9.3 Expected input/output
Input:
- real radar manifest with device/site fields
- trained Phase 2 checkpoint

Output:
- stratified evaluation tables
- failure-case list for poor-quality or out-of-domain recordings

### 9.4 Notes / optimizations
Device/site leakage can produce overly optimistic results. Phase 2 completion
requires at least one split that evaluates unseen subjects, and preferably
unseen devices or sites if the data permits.

## 10. Inference and Deployment Compatibility

### 10.1 Task
Define how a real radar recording becomes a ResSleepNet prediction at inference.

### 10.2 Subtask
- Package preprocessing parameters.
- Store model checkpoint and metadata together.
- Produce per-night outputs:
  - sleep-stage probabilities
  - predicted sleep stage
  - AHI prediction
  - epoch quality mask
  - optional uncertainty score
- Make inference deterministic unless stochastic views are explicitly requested.

### 10.3 Expected input/output
Input:
- one real radar recording
- Phase 2 checkpoint

Output:
- prediction JSON/CSV
- optional diagnostic plots

### 10.4 Notes / optimizations
The inference path should not require SHHS files. It should only require real
radar input, preprocessing config, and checkpoint files.

## 11. RTX 3090 Resource Strategy

### 11.1 Task
Keep Phase 2 training stable on a single RTX 3090.

### 11.2 Subtask
- Use chunk SSL for early adaptation.
- Use full-night training only for final temporal fine-tuning.
- Keep default full-night batch size at 1.
- Track GPU memory at smoke, first epoch, and long run.
- Prefer cached real radar arrays over raw radar parsing in the training loop.

### 11.3 Expected input/output
Input:
- real radar cache
- selected checkpoint
- training config

Output:
- stable training logs
- resource report with GPU id, peak memory, batch size, chunk size, and steps

### 11.4 Notes / optimizations
If OOM occurs, reduce in this order: full-night batch size, number of views,
chunk epochs, steps per epoch, then model trainable scope.

## 12. Phase 2 Acceptance Criteria

### 12.1 Task
Define when Phase 2 is complete enough to proceed to later work.

### 12.2 Required checks
- Real radar manifest can be generated and validated.
- Real radar cache can be built without changing the main model input shape.
- Real radar signal arrays are finite and shaped `[1228800, 1]`.
- Real radar quality masks and optional labels align to 1200 epochs.
- Real-vs-pseudo domain diagnostics are generated.
- Real radar SSL smoke run completes on RTX 3090.
- Real radar supervised or semi-supervised smoke run completes if labels exist.
- Evaluation report is generated for real radar.
- Phase 1 pseudo-radar performance can still be evaluated after Phase 2
  adaptation to detect forgetting.

### 12.3 Completion standard
Phase 2 is complete only when:

- the real radar preprocessing/inference path is reproducible;
- at least one real-radar checkpoint can be trained or adapted without NaN/Inf
  loss;
- evaluation reports include real-radar metrics or clearly marked unlabeled QC
  metrics;
- device/site/subject split assumptions are documented;
- RTX 3090 strict smoke acceptance passes.

## Assumptions

- Phase 1 strict acceptance has passed.
- Phase 2 starts with the existing one-dimensional ResSleepNet input contract.
- Raw radar tensor modeling is out of scope unless a separate Phase 2 branch is
  explicitly approved.
- If real radar labels are unavailable, Phase 2 should not claim supervised
  real-radar accuracy.
- Any real radar preprocessing code must separate raw-data conversion from model
  training, so training does not parse raw radar files in the loop.
