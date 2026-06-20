"""Physics-inspired pseudo-mmWave respiratory signal simulation.

The simulator produces the same one-dimensional, demodulated respiratory proxy
that the current ResSleepNet demo reads as `signal_radar`. It deliberately does
not create range-Doppler tensors or raw radar cubes because Phase 1 keeps the
original model input contract unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy import signal as scipy_signal

from .constants import DOMAIN_NAMES, TARGET_FS


SPEED_OF_LIGHT = 299_792_458.0
RESPIRATORY_BAND_HZ = (0.10, 0.70)


@dataclass(frozen=True)
class RadarSimulationParams:
    """Randomized radar observation parameters for one generated view."""

    center_frequency_ghz: float
    chest_displacement_mm: float
    snr_db: float
    phase_offset_rad: float
    iq_gain_imbalance: float
    iq_phase_imbalance_rad: float
    dc_i: float
    dc_q: float
    multipath_gain: float
    multipath_phase_rad: float
    colored_noise_scale: float
    baseline_drift_scale: float
    motion_spike_prob: float
    dropout_prob: float
    range_leakage: float
    unwrap_error_scale: float


def robust_normalize(x: np.ndarray, clip: float = 8.0) -> np.ndarray:
    """Median/IQR normalize a signal without trusting absolute amplitude."""

    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    median = np.median(x)
    q25, q75 = np.percentile(x, [25, 75])
    scale = q75 - q25
    if not np.isfinite(scale) or scale < 1e-6:
        scale = np.std(x)
    if not np.isfinite(scale) or scale < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    x = (x - median) / scale
    return np.clip(x, -clip, clip).astype(np.float32)


def _bounded_respiratory_latent(x: np.ndarray) -> np.ndarray:
    """Map arbitrary belt amplitude to a bounded displacement driver.

    SHHS belt amplitudes are not calibrated physical displacement. Directly
    multiplying an IQR-normalized signal by millimeters can create unrealistic
    multi-wrap radar phase excursions. The bounded latent keeps the rhythm and
    relative pauses while making `chest_displacement_mm` behave like an actual
    peak displacement scale.
    """

    return np.tanh(robust_normalize(x) / 3.0).astype(np.float32)


def sample_radar_params(
    rng: np.random.Generator,
    domain_label: Optional[int] = None,
) -> RadarSimulationParams:
    """Sample one simulator setting.

    Domain labels match `DOMAIN_NAMES`:
    1/2 are 60 GHz clean/noisy, 3/4 are 77 GHz clean/noisy. Label 0 is reserved
    for clean respiratory belt inputs and is not sampled here.
    """

    if domain_label is None:
        domain_label = int(rng.integers(1, len(DOMAIN_NAMES)))
    if domain_label not in (1, 2, 3, 4):
        raise ValueError("radar domain_label must be one of 1, 2, 3, 4")

    is_60 = domain_label in (1, 2)
    is_noisy = domain_label in (2, 4)
    center = rng.normal(60.5 if is_60 else 77.0, 0.8 if is_60 else 1.0)
    snr_db = rng.uniform(14.0, 28.0) if not is_noisy else rng.uniform(4.0, 14.0)
    artifact_scale = 1.0 if not is_noisy else 1.5

    return RadarSimulationParams(
        center_frequency_ghz=float(center),
        chest_displacement_mm=float(rng.uniform(0.5, 3.0)),
        snr_db=float(snr_db),
        phase_offset_rad=float(rng.uniform(-np.pi, np.pi)),
        iq_gain_imbalance=float(rng.uniform(0.92, 1.08)),
        iq_phase_imbalance_rad=float(rng.uniform(-0.08, 0.08) * artifact_scale),
        dc_i=float(rng.uniform(-0.12, 0.12) * artifact_scale),
        dc_q=float(rng.uniform(-0.12, 0.12) * artifact_scale),
        multipath_gain=float(rng.uniform(0.0, 0.12) * artifact_scale),
        multipath_phase_rad=float(rng.uniform(-np.pi, np.pi)),
        colored_noise_scale=float(rng.uniform(0.002, 0.02) * artifact_scale),
        baseline_drift_scale=float(rng.uniform(0.002, 0.025) * artifact_scale),
        motion_spike_prob=float(rng.uniform(0.00002, 0.00012) * artifact_scale),
        dropout_prob=float(rng.uniform(0.00001, 0.00012) * artifact_scale),
        range_leakage=float(rng.uniform(0.0, 0.08) * artifact_scale),
        unwrap_error_scale=float(rng.uniform(0.0, 0.006) * artifact_scale),
    )


def _colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    y = np.empty_like(white)
    acc = 0.0
    for i, value in enumerate(white):
        acc = 0.985 * acc + 0.015 * float(value)
        y[i] = acc
    return robust_normalize(y, clip=4.0)


def _slow_drift(n: int, rng: np.random.Generator) -> np.ndarray:
    anchors = max(8, n // (30 * 1024))
    control = rng.normal(0.0, 1.0, size=anchors).astype(np.float32)
    xp = np.linspace(0, n - 1, anchors)
    x = np.arange(n)
    return robust_normalize(np.interp(x, xp, control).astype(np.float32), clip=3.0)


def _apply_motion_spikes(
    signal: np.ndarray,
    rng: np.random.Generator,
    prob: float,
) -> np.ndarray:
    out = signal.copy()
    n = out.size
    n_spikes = int(rng.poisson(max(0.0, prob) * n))
    for _ in range(n_spikes):
        center = int(rng.integers(0, n))
        width = int(rng.integers(8, 180))
        start = max(0, center - width // 2)
        end = min(n, start + width)
        if end <= start:
            continue
        pulse = np.hanning(end - start).astype(np.float32)
        out[start:end] += rng.normal(0.0, 4.0) * pulse
    return out


def _apply_dropouts(
    signal: np.ndarray,
    rng: np.random.Generator,
    prob: float,
) -> np.ndarray:
    out = signal.copy()
    n = out.size
    n_dropouts = int(rng.poisson(max(0.0, prob) * n))
    for _ in range(n_dropouts):
        start = int(rng.integers(0, n))
        width = int(rng.integers(64, 1024))
        end = min(n, start + width)
        if end <= start:
            continue
        fill = out[start - 1] if start > 0 else 0.0
        out[start:end] = fill + rng.normal(0.0, 0.03, size=end - start)
    return out


def _respiratory_bandpass(
    signal: np.ndarray,
    fs: float = TARGET_FS,
    low_hz: float = RESPIRATORY_BAND_HZ[0],
    high_hz: float = RESPIRATORY_BAND_HZ[1],
) -> np.ndarray:
    """Suppress simulator-induced drift while preserving respiratory rhythm."""

    x = np.asarray(signal, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < int(fs * 30):
        return robust_normalize(x)
    high = min(high_hz, fs * 0.45)
    low = min(low_hz, high * 0.5)
    if low <= 0 or high <= low:
        return robust_normalize(x)
    sos = scipy_signal.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    filtered = scipy_signal.sosfiltfilt(sos, x).astype(np.float32)
    return robust_normalize(filtered)


def simulate_radar_waveform(
    clean_respiratory: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    params: Optional[RadarSimulationParams] = None,
    return_metadata: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, object]]]:
    """Generate one demodulated radar-like respiratory waveform.

    Parameters
    ----------
    clean_respiratory:
        One-dimensional clean belt-derived latent respiratory signal.
    rng:
        Numpy random generator. A new default generator is used when omitted.
    params:
        Optional fixed simulator parameters. When omitted, randomized 60/77 GHz
        radar parameters are sampled.
    return_metadata:
        If true, return `(waveform, metadata)`.
    """

    rng = rng or np.random.default_rng()
    x_clean = _bounded_respiratory_latent(clean_respiratory)
    if x_clean.size == 0:
        empty = np.zeros((0, 1), dtype=np.float32)
        if return_metadata:
            return empty, {"domain_label": 1, "params": {}}
        return empty

    params = params or sample_radar_params(rng)
    wavelength_m = SPEED_OF_LIGHT / (params.center_frequency_ghz * 1e9)
    displacement_m = (
        x_clean * params.chest_displacement_mm * 1e-3
        + _slow_drift(x_clean.size, rng) * params.baseline_drift_scale * 1e-3
    )
    phase = 4.0 * np.pi * displacement_m / wavelength_m + params.phase_offset_rad

    multipath = params.multipath_gain * np.exp(
        1j * (phase * (1.0 + params.range_leakage) + params.multipath_phase_rad)
    )
    iq = np.exp(1j * phase) + multipath
    i = np.real(iq) * params.iq_gain_imbalance + params.dc_i
    q = np.imag(iq) + params.iq_phase_imbalance_rad * np.real(iq) + params.dc_q

    signal_power = max(float(np.var(i) + np.var(q)), 1e-8)
    noise_power = signal_power / (10.0 ** (params.snr_db / 10.0))
    noise_std = np.sqrt(noise_power / 2.0)
    i = i + rng.normal(0.0, noise_std, size=i.size)
    q = q + rng.normal(0.0, noise_std, size=q.size)
    i = i + _colored_noise(i.size, rng) * params.colored_noise_scale
    q = q + _colored_noise(q.size, rng) * params.colored_noise_scale

    phase_est = np.unwrap(np.arctan2(q, i))
    if params.unwrap_error_scale > 0:
        phase_est += _colored_noise(phase_est.size, rng) * params.unwrap_error_scale

    radar = phase_est * wavelength_m / (4.0 * np.pi)
    radar = robust_normalize(radar)
    radar = _apply_motion_spikes(radar, rng, params.motion_spike_prob)
    radar = _apply_dropouts(radar, rng, params.dropout_prob)
    radar = _respiratory_bandpass(radar)
    radar = robust_normalize(radar).reshape(-1, 1).astype(np.float32)

    if return_metadata:
        domain_label = infer_domain_label(params)
        return radar, {
            "domain_label": domain_label,
            "params": asdict(params),
            "postprocess": {"respiratory_bandpass_hz": list(RESPIRATORY_BAND_HZ)},
        }
    return radar


def infer_domain_label(params: RadarSimulationParams) -> int:
    """Infer the 5-way domain class used by ResSleepNet's domain head."""

    is_60 = params.center_frequency_ghz < 68.0
    is_noisy = params.snr_db < 12.0 or params.motion_spike_prob > 0.0005
    if is_60:
        return 2 if is_noisy else 1
    return 4 if is_noisy else 3


def augment_belt_view(
    clean_respiratory: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Create a lightly augmented belt view for paired SSL."""

    rng = rng or np.random.default_rng()
    x = robust_normalize(clean_respiratory)
    gain = rng.uniform(0.75, 1.35)
    offset = rng.normal(0.0, 0.08)
    noise = rng.normal(0.0, rng.uniform(0.01, 0.08), size=x.size)
    drift = _slow_drift(x.size, rng) * rng.uniform(0.0, 0.08)
    x = gain * x + offset + noise + drift
    return robust_normalize(x).reshape(-1, 1).astype(np.float32)
