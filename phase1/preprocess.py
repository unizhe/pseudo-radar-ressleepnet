"""Preprocess SHHS respiratory belts into ResSleepNet-compatible caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

from .constants import (
    DOMAIN_NAMES,
    EPOCHS_PER_NIGHT,
    FULL_NIGHT_SAMPLES,
    N_DOMAIN_CLASSES,
    N_SLEEP_CLASSES,
    RESPIRATORY_CHANNEL_PRIORITY,
    SAMPLES_PER_EPOCH,
    SECONDS_PER_EPOCH,
    TARGET_FS,
    UNKNOWN_STAGE,
)
from .radar_simulator import robust_normalize
from .shhs_manifest import map_sleep_stages, parse_sleep_stages


def _import_pyedflib():
    try:
        import pyedflib  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pyedflib is required for SHHS EDF preprocessing. Install it with "
            "`pip install pyedflib`."
        ) from exc
    return pyedflib


def _find_channel(labels: Sequence[str], target: str) -> Optional[int]:
    target_l = target.lower()
    for i, label in enumerate(labels):
        if label.lower() == target_l:
            return i
    return None


def read_respiratory_channels(
    edf_path: Path,
    channel_priority: Sequence[str] = RESPIRATORY_CHANNEL_PRIORITY,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Read available respiratory channels from one EDF."""

    pyedflib = _import_pyedflib()
    reader = pyedflib.EdfReader(str(edf_path))
    channels: Dict[str, np.ndarray] = {}
    sample_rates: Dict[str, float] = {}
    try:
        labels = [str(label) for label in reader.getSignalLabels()]
        for channel_name in channel_priority:
            idx = _find_channel(labels, channel_name)
            if idx is None:
                continue
            raw = reader.readSignal(idx).astype(np.float32)
            channels[channel_name] = raw
            sample_rates[channel_name] = float(reader.getSampleFrequency(idx))
    finally:
        reader.close()
    if not channels:
        raise ValueError(f"no respiratory channels found in {edf_path}")
    return channels, sample_rates


def bandpass_respiratory(
    x: np.ndarray,
    fs: float,
    low_hz: float = 0.05,
    high_hz: float = 1.0,
) -> np.ndarray:
    """Bandpass a respiratory signal while tolerating short or low-rate inputs."""

    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size < max(int(fs * 10), 32):
        return robust_normalize(x)
    high = min(high_hz, fs * 0.45)
    low = min(low_hz, high * 0.5)
    if low <= 0 or high <= low:
        return robust_normalize(x)
    detrended = scipy_signal.detrend(x, type="linear")
    sos = scipy_signal.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    filtered = scipy_signal.sosfiltfilt(sos, detrended).astype(np.float32)
    return robust_normalize(filtered)


def combine_respiratory_latent(
    channels: Dict[str, np.ndarray],
    sample_rates: Dict[str, float],
) -> Tuple[np.ndarray, float, str]:
    """Create one robust latent respiratory signal from available channels."""

    selected = [ch for ch in ("THOR RES", "ABDO RES") if ch in channels]
    if not selected:
        selected = [ch for ch in RESPIRATORY_CHANNEL_PRIORITY if ch in channels][:1]
    if not selected:
        raise ValueError("no usable respiratory channel")

    target_fs = sample_rates[selected[0]]
    processed = []
    min_len = None
    for ch in selected:
        x = bandpass_respiratory(channels[ch], sample_rates[ch])
        if sample_rates[ch] != target_fs:
            target_len = int(round(x.size * target_fs / sample_rates[ch]))
            x = scipy_signal.resample(x, target_len).astype(np.float32)
        min_len = x.size if min_len is None else min(min_len, x.size)
        processed.append(x)
    assert min_len is not None
    stacked = np.stack([x[:min_len] for x in processed], axis=0)
    latent = robust_normalize(np.mean(stacked, axis=0))
    return latent, float(target_fs), "|".join(selected)


def resample_and_pad_to_ressleepnet(
    x: np.ndarray,
    fs: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an arbitrary-length signal into `[1200*1024, 1]` plus mask."""

    x = np.asarray(x, dtype=np.float32).reshape(-1)
    available_epochs = int(np.floor((x.size / fs) / SECONDS_PER_EPOCH))
    valid_epochs = int(min(max(available_epochs, 0), EPOCHS_PER_NIGHT))
    output = np.zeros(FULL_NIGHT_SAMPLES, dtype=np.float32)
    is_signal = np.zeros(EPOCHS_PER_NIGHT, dtype=np.uint8)
    if valid_epochs == 0:
        return output.reshape(-1, 1), is_signal.reshape(-1, 1)

    source_len = int(round(valid_epochs * SECONDS_PER_EPOCH * fs))
    target_len = valid_epochs * SAMPLES_PER_EPOCH
    source = x[: min(source_len, x.size)]
    if source.size < source_len:
        source = np.pad(source, (0, source_len - source.size))
    resampled = scipy_signal.resample(source, target_len).astype(np.float32)
    output[:target_len] = robust_normalize(resampled)
    is_signal[:valid_epochs] = 1
    return output.reshape(-1, 1), is_signal.reshape(-1, 1)


def build_sleep_arrays(
    annotation_path: Path,
    signal_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = parse_sleep_stages(annotation_path)
    mapped = map_sleep_stages(raw)
    labels = np.full(EPOCHS_PER_NIGHT, UNKNOWN_STAGE, dtype=np.int16)
    n = min(EPOCHS_PER_NIGHT, mapped.size)
    labels[:n] = mapped[:n]
    label_mask = labels >= 0
    valid_mask = (signal_mask.reshape(-1).astype(bool)) & label_mask
    one_hot = np.zeros((EPOCHS_PER_NIGHT, N_SLEEP_CLASSES), dtype=np.float32)
    valid_indices = np.where(valid_mask)[0]
    one_hot[valid_indices, labels[valid_indices]] = 1.0
    return labels.reshape(-1, 1), one_hot, valid_mask.astype(np.uint8).reshape(-1, 1)


def one_hot_domain(domain_index: int) -> np.ndarray:
    domain = np.zeros(N_DOMAIN_CLASSES, dtype=np.float32)
    domain[int(domain_index)] = 1.0
    return domain


def preprocess_night(row: pd.Series, output_dir: Path, overwrite: bool = False) -> Dict[str, object]:
    cohort = str(row["cohort"])
    nsrrid = str(row["nsrrid"])
    out_path = output_dir / cohort / f"{cohort}-{nsrrid}.npz"
    if out_path.exists() and not overwrite:
        return {"cache_path": str(out_path), "preprocess_ok": True, "preprocess_note": "exists"}

    edf_path = Path(str(row["edf_path"]))
    annotation_path = Path(str(row["annotation_path"]))
    if not edf_path.exists():
        raise FileNotFoundError(edf_path)
    if not annotation_path.exists():
        raise FileNotFoundError(annotation_path)

    channels, sample_rates = read_respiratory_channels(edf_path)
    latent, fs, used_channels = combine_respiratory_latent(channels, sample_rates)
    signal_respi, signal_mask = resample_and_pad_to_ressleepnet(latent, fs)
    label_int, sleep_label, is_data = build_sleep_arrays(annotation_path, signal_mask)
    ahi = np.asarray([[float(row["ahi"])]], dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "cohort": cohort,
        "nsrrid": nsrrid,
        "source_edf": str(edf_path),
        "source_annotation": str(annotation_path),
        "used_channels": used_channels,
        "source_fs": fs,
        "target_fs": TARGET_FS,
        "domain": DOMAIN_NAMES[0],
    }
    np.savez_compressed(
        out_path,
        signal_respi=signal_respi.astype(np.float32),
        is_data=is_data.astype(np.uint8),
        signal_is_data=signal_mask.astype(np.uint8),
        sleep_label=sleep_label.astype(np.float32),
        sleep_label_int=label_int.astype(np.int16),
        AHI=ahi,
        domain_label=one_hot_domain(0),
        metadata=json.dumps(metadata),
    )
    return {
        "cache_path": str(out_path),
        "preprocess_ok": True,
        "preprocess_note": "created",
        "used_channels": used_channels,
        "valid_epochs": int(is_data.sum()),
    }


def preprocess_manifest(
    manifest_path: Path,
    output_dir: Path,
    output_manifest: Path,
    splits: Optional[Iterable[str]] = None,
    max_nights: Optional[int] = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    if "has_required_inputs" in df.columns:
        df = df[df["has_required_inputs"].astype(bool)]
    if splits:
        df = df[df["split"].isin(list(splits))]
    if max_nights is not None:
        df = df.head(max_nights)

    rows = []
    for _, row in df.iterrows():
        record = row.to_dict()
        try:
            record.update(preprocess_night(row, output_dir, overwrite=overwrite))
        except Exception as exc:
            record.update(
                {
                    "cache_path": "",
                    "preprocess_ok": False,
                    "preprocess_note": str(exc),
                    "valid_epochs": 0,
                }
            )
        rows.append(record)
        print(record["cohort"], record["nsrrid"], record["preprocess_note"])

    out = pd.DataFrame(rows)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_manifest, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess SHHS respiratory signals.")
    parser.add_argument("--manifest", default="phase1_cache/manifest.csv", type=Path)
    parser.add_argument("--output-dir", default="phase1_cache/clean", type=Path)
    parser.add_argument("--output-manifest", default="phase1_cache/cache_manifest.csv", type=Path)
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--max-nights", default=None, type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out = preprocess_manifest(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        output_manifest=args.output_manifest,
        splits=args.splits,
        max_nights=args.max_nights,
        overwrite=args.overwrite,
    )
    ok = int(out["preprocess_ok"].sum()) if not out.empty else 0
    print(f"preprocessed {ok}/{len(out)} nights")
    print(f"wrote cache manifest to {args.output_manifest}")


if __name__ == "__main__":
    main()

