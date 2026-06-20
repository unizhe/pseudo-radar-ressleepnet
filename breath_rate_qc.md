# Phase 1B Breath-Rate QC Report

## Scope

This report investigates the high breath-rate QC error observed in the Phase 1B
pilot no-domain run:

- Eval report: `phase1_runs/phase1b_pilot/no_domain/eval_report.json`
- Pilot cache: `phase1_cache/phase1b_pilot_cache_manifest.csv`
- Test split: 26 nights
- Radar views checked: 8 per night, 208 total views

No medium/full run was started.

## Files Generated

- `phase1_runs/phase1b_pilot/no_domain/breath_rate_qc/breath_rate_qc_summary.json`
- `phase1_runs/phase1b_pilot/no_domain/breath_rate_qc/breath_rate_qc_by_night.csv`
- `phase1_runs/phase1b_pilot/no_domain/breath_rate_qc/breath_rate_qc_by_view.csv`
- `phase1_runs/phase1b_pilot/no_domain/breath_rate_qc/breath_rate_qc_band_compare.csv`
- `phase1_runs/phase1b_pilot/no_domain/breath_rate_qc/breath_rate_qc_ideal_compare.csv`

The QC rerun uses the same AR(1) colored-noise process as the simulator, but
implemented with `scipy.signal.lfilter` for speed. The aggregate error matches
the eval report closely: eval reported 8.483 bpm; QC rerun measured 8.399 bpm.

## Findings

### 1. Sampling Rate Consistency

Sampling-rate configuration is internally consistent.

- `SAMPLES_PER_EPOCH = 1024`
- `SECONDS_PER_EPOCH = 30`
- `TARGET_FS = 1024 / 30 = 34.133333 Hz`
- `SAMPLES_PER_EPOCH / TARGET_FS = 30.0 sec`
- All 26 checked test nights have `source_fs = 10.0 Hz`
- All cached outputs have `target_fs = 34.133333 Hz`

There is no evidence that the breath-rate QC failure is caused by inconsistent
cache sampling rate.

### 2. Epoch/Window Length Assumptions

The estimator uses Welch PSD with:

- `fs = TARGET_FS = 34.133333 Hz`
- `nperseg = min(signal_length, fs * 120)`
- breath search band: `0.08 Hz` to `0.7 Hz`
- bpm conversion: `bpm = Hz * 60`

The 120-second Welch window gives about `0.008333 Hz = 0.5 bpm` frequency
resolution. This matches the observed rounded peak values at 5.0, 5.5, 6.0,
7.5 bpm, etc.

The epoch length and window assumption are consistent with the cache time axis.

### 3. Unit Conversion

No Hz/bpm conversion bug was found.

The estimator explicitly returns:

```python
freqs[band][idx] * 60.0
```

The observed 5.0 bpm radar peaks correspond to the lower search boundary:

- lower boundary: `0.08 Hz`
- `0.08 * 60 = 4.8 bpm`
- Welch grid rounds this to approximately 5.0 bpm

This is not a unit conversion error. It is the estimator selecting the lower
edge of the search band.

### 4. PSD Peak Location

The clean belt PSD peaks are mostly plausible:

- clean mean peak: 13.65 bpm
- clean non-physiologic nights, using `<6 or >30 bpm`: 5/26

The pseudo-radar PSD peaks are not plausible in most views:

- radar mean peak: 5.31 bpm
- radar non-physiologic views, using `<6 or >30 bpm`: 189/208
- rounded radar peak distribution:
  - 5.0 bpm: 161 views
  - 5.5 bpm: 28 views
  - 6.0 bpm: 12 views
  - 6.5 bpm: 3 views
  - 12.0 bpm: 2 views
  - 15.0 bpm: 1 view
  - 15.5 bpm: 1 view

This means the PSD failure is widespread, not concentrated in a few isolated
views.

### 5. Error Concentration

Breath-rate error is widespread across views and nights.

View-level error:

- mean absolute error: 8.40 bpm
- median absolute error: 9.00 bpm
- 75th percentile: 12.00 bpm
- 90th percentile: 15.00 bpm
- views with error > 3 bpm: 164/208
- views with error > 6 bpm: 155/208
- views with error > 10 bpm: 69/208

Night-level mean error:

- mean: 8.40 bpm
- median: 8.75 bpm

Top failing nights have all 8 views wrong, usually because radar peaks collapse
to 5.0 to 5.5 bpm while clean peaks are 15 to 27 bpm.

### 6. Resampling and Time-Axis Mismatch

No evidence of a global time-axis scaling bug was found.

If the cache used 10 Hz samples while the estimator assumed 34.13 Hz, peak
frequencies would scale by about `34.13 / 10 = 3.41`. If the inverse happened,
they would scale by about `10 / 34.13 = 0.293`. The observed failure is not a
consistent multiplicative shift. Instead, radar peaks collapse near the
estimator lower bound.

The time axis after resampling appears correct.

### 7. Simulator Effects

The main issue is in the randomized pseudo-radar signal distribution and the
post-simulation spectral content.

Evidence:

1. With ideal radar parameters, no drift/noise/multipath/dropout/unwrap error,
   and small chest displacement, pseudo-radar preserves clean breath-rate peaks.

   Mean error by ideal chest displacement:

   | Ideal displacement | Mean error |
   |---:|---:|
   | 0.1 mm | 0.00 bpm |
   | 0.25 mm | 0.00 bpm |
   | 0.5 mm | 0.00 bpm |
   | 1.0 mm | 0.00 bpm |
   | 1.5 mm | 0.10 bpm |
   | 3.0 mm | 1.00 bpm |
   | 8.0 mm | 2.83 bpm |

2. With randomized simulator parameters, radar peaks collapse near 5 bpm.

3. Raising the estimator lower bound reduces non-physiologic outputs but does
   not fully fix the mismatch:

   | Estimator band | Radar mean peak | Mean error | Non-phys views |
   |---|---:|---:|---:|
   | 0.08-0.7 Hz | 5.31 bpm | 8.40 bpm | 189/208 |
   | 0.12-0.7 Hz | 7.71 bpm | 6.79 bpm | 0/208 |
   | 0.15-0.7 Hz | 9.20 bpm | 6.21 bpm | 0/208 |

4. Linear detrending before PSD did not materially change the peaks, so the
   issue is not only a simple linear trend. The lower-band dominance is likely
   caused by a combination of simulator low-frequency drift, colored noise,
   phase wrapping/unwrapping behavior at larger displacement, dropout/motion
   artifacts, and final robust normalization without respiratory-band
   filtering.

No single simulator parameter had a strong linear correlation with error. Noisy
domains were worse on average, but even clean simulator domains had large
errors:

| Domain label | Views | Mean error | Median error | Max error |
|---:|---:|---:|---:|---:|
| 1 | 46 | 7.65 | 8.25 | 22.0 |
| 2 | 56 | 9.17 | 10.00 | 22.0 |
| 3 | 50 | 7.68 | 8.00 | 15.0 |
| 4 | 56 | 8.88 | 8.75 | 22.0 |

## Root Cause

The high breath-rate QC error is not caused by sampling-rate mismatch, epoch
length mismatch, Hz/bpm conversion, or a global resampling time-axis error.

The primary cause is that the current randomized pseudo-radar simulator often
produces a waveform whose strongest PSD component inside the respiratory search
band is near the lower band edge around 5 bpm. The estimator then correctly
selects that dominant low-frequency component, but that component is not the
true respiratory rhythm preserved in the clean belt.

In short:

```text
clean belt respiratory peak is usually plausible
randomized pseudo-radar waveform often has dominant low-frequency energy
breath-rate estimator picks the low-frequency pseudo-radar peak
QC error becomes widespread and high
```

## Recommended Fixes

### Fix 1: Add Simulator Breath-Rate Preservation QC

After `simulate_radar_waveform`, compute clean and radar dominant breath-rate
on the generated view. Reject or resample simulator parameters when:

- `abs(clean_bpm - radar_bpm) > 3 bpm`, or
- radar peak is outside a physiological band such as 6 to 30 bpm, or
- radar respiratory-band energy ratio is too low.

This is the most direct fix because Phase 1 assumes pseudo-radar should preserve
the underlying respiratory rhythm.

### Fix 2: Add Post-Simulation Respiratory Bandpass

After phase demodulation and before final robust normalization, apply a
respiratory bandpass filter or high-pass filter, for example:

- conservative: `0.08-0.7 Hz`
- stricter adult sleep QC: `0.12-0.7 Hz`
- if avoiding 5 bpm lower-edge lock: `0.15-0.7 Hz`

Do not only change the estimator band. The waveform fed to the model should
also avoid simulator-induced low-frequency dominance.

### Fix 3: Narrow Randomized Artifact Ranges for Pilot

For Phase 1B pilot, reduce simulator severity before trying medium/full:

- lower `baseline_drift_scale`
- lower `colored_noise_scale`
- lower `dropout_prob`
- lower `motion_spike_prob`
- lower `unwrap_error_scale`
- cap effective chest displacement or use a smaller physical displacement range
  when phase unwrap is enabled

The ideal-parameter check shows the basic radar path can preserve the breath
rate, so the current randomization is too aggressive for a pilot acceptance
simulator.

### Fix 4: Improve Breath-Rate Estimator Robustness

The current estimator uses a full-night PSD and picks one global maximum. It is
sensitive to low-frequency artifacts. A more robust QC estimator should:

- compute breath rate in sliding windows, e.g. 2 to 5 minutes;
- reject windows with low respiratory-band energy or low peak prominence;
- report median valid window breath rate rather than one full-night peak;
- include peak prominence or band-energy ratio in the QC report.

This should be used for QC, not as a replacement for fixing the simulator.

### Fix 5: Add PSD Diagnostics to Evaluation JSON

Extend evaluation output with:

- clean dominant bpm
- radar dominant bpm per view
- radar non-physiologic view count
- clean/radar respiratory-band energy ratio
- clean/radar peak prominence
- per-night breath-rate error distribution

The current eval report only stores a global mean error, which hides whether
failures are widespread.

## Suggested Next Step

Before any medium/full run:

1. Patch the simulator to preserve respiratory-band peaks.
2. Re-run only the Phase 1B pilot evaluation/visualization.
3. Require:
   - mean breath-rate error <= 3 bpm;
   - non-physiologic radar views < 10%;
   - no systematic lower-edge peak at 5 bpm;
   - no degradation of clean belt metrics.

Only after this breath-rate QC passes should domain-weight sweeps or medium
training be considered.

## Simulator Fix Applied

The simulator was patched in `phase1/radar_simulator.py`.

Changes:

- Added post-simulation respiratory bandpass filtering at `0.10-0.70 Hz`.
- Reduced randomized artifact severity for pilot use:
  - lower drift scale;
  - lower colored-noise scale;
  - lower dropout and motion spike probabilities;
  - lower unwrap error;
  - smaller IQ/DC/multipath/range-leakage perturbations.
- Added bounded respiratory latent mapping before physical phase simulation:

```python
x_clean = tanh(robust_normalize(clean_respiratory) / 3.0)
```

Reason:

SHHS belt amplitude is not calibrated physical displacement. Directly using the
IQR-normalized belt value as millimeters can create unrealistic multi-wrap radar
phase excursions. Bounding the latent keeps respiratory rhythm and pauses while
making `chest_displacement_mm` behave like an actual peak displacement scale.

## Post-Fix QC Result

Post-fix QC was rerun on the same Phase 1B pilot test split:

- Output directory:
  `phase1_runs/phase1b_pilot/no_domain/breath_rate_qc_after_simfix_v2/`
- Test nights: 26
- Radar views: 208
- Source sampling rate: all `10.0 Hz`
- Target sampling rate: all `34.133333 Hz`
- Simulator postprocess band: `0.10-0.70 Hz`

Main comparison:

| Metric | Before fix | After bandpass/range narrowing | After bounded latent fix |
|---|---:|---:|---:|
| Mean abs error | 8.40 bpm | 4.04 bpm | 2.58 bpm |
| Median abs error | 9.00 bpm | 2.00 bpm | 0.00 bpm |
| 75th percentile error | 12.00 bpm | 7.00 bpm | 3.00 bpm |
| 90th percentile error | 15.00 bpm | 11.50 bpm | 8.15 bpm |
| Non-phys radar views | 189/208 | 0/208 | 0/208 |
| Radar mean bpm | 5.31 | 10.63 | 13.70 |
| Clean mean bpm | 13.65 | 13.65 | 13.65 |

The simulator fix resolves the systematic 5 bpm lower-edge lock and brings mean
breath-rate error below the current 3 bpm pilot threshold.

Remaining failures are no longer universal. They are concentrated in:

- one high clean-breath-rate outlier around 27 bpm;
- several clean bradypnea-like nights around 5 bpm, which are already outside
  the nominal physiological QC range used for radar.

Post-fix top-line status:

```text
Sampling rate: pass
Epoch/window length: pass
Hz-to-bpm conversion: pass
Resampling time axis: pass
Pseudo-radar non-physiologic peak collapse: fixed
Mean breath-rate QC error: pass, 2.58 bpm
Outlier handling: still needs robust per-window QC
```

## Updated Recommendation

The simulator is now stable enough to rerun Phase 1B pilot evaluation and
visualization, but still not enough to enter medium/full directly.

Next steps:

1. Re-run Phase 1B pilot no-domain evaluation/visualization with the patched
   simulator.
2. Confirm the eval report breath-rate error is near the post-fix QC value
   around 2.6 bpm.
3. Add robust sliding-window breath-rate QC so bradypnea-like clean nights and
   high-rate outliers do not dominate a full-night single-peak estimate.
4. Only after the patched pilot report passes should domain-weight sweeps be
   retried on pilot:
   - `0.001`
   - `0.01`
   - `0.05`
