"""tf.data builders over Phase 1 cached SHHS nights."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from .constants import (
    EPOCHS_PER_NIGHT,
    FULL_NIGHT_SAMPLES,
    N_DOMAIN_CLASSES,
    N_SLEEP_CLASSES,
    SAMPLES_PER_EPOCH,
)
from .preprocess import one_hot_domain
from .radar_simulator import augment_belt_view, simulate_radar_waveform


def load_cached_sample(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as data:
        return {
            "signal_respi": data["signal_respi"].astype(np.float32),
            "is_data": data["is_data"].astype(bool),
            "sleep_label": data["sleep_label"].astype(np.float32),
            "sleep_label_int": data["sleep_label_int"].astype(np.int16),
            "AHI": data["AHI"].astype(np.float32),
            "domain_label": data["domain_label"].astype(np.float32),
        }


def load_cache_manifest(
    cache_manifest: Path,
    split: Optional[str] = None,
    require_ok: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(cache_manifest)
    if require_ok and "preprocess_ok" in df.columns:
        df = df[df["preprocess_ok"].astype(bool)]
    if split is not None:
        df = df[df["split"] == split]
    df = df[df["cache_path"].astype(str).str.len() > 0]
    return df.reset_index(drop=True)


def _as_supervised_tuple(
    sample: Dict[str, np.ndarray],
    mode: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.float32, np.ndarray]:
    clean = sample["signal_respi"]
    domain = sample["domain_label"]
    if mode == "belt":
        x = augment_belt_view(clean, rng)
        domain = one_hot_domain(0)
    elif mode == "radar":
        x, metadata = simulate_radar_waveform(clean, rng, return_metadata=True)
        domain = one_hot_domain(int(metadata["domain_label"]))
    elif mode == "mixed":
        if rng.random() < 0.5:
            x = augment_belt_view(clean, rng)
            domain = one_hot_domain(0)
        else:
            x, metadata = simulate_radar_waveform(clean, rng, return_metadata=True)
            domain = one_hot_domain(int(metadata["domain_label"]))
    else:
        raise ValueError("mode must be one of: belt, radar, mixed")

    return (
        x.astype(np.float32),
        sample["sleep_label"].astype(np.float32),
        sample["is_data"].astype(bool),
        np.float32(sample["AHI"].reshape(-1)[0]),
        domain.astype(np.float32),
    )


def make_supervised_dataset(
    cache_manifest: Path,
    split: str,
    batch_size: int = 1,
    mode: str = "radar",
    shuffle: bool = True,
    repeat: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create full-night supervised dataset matching `pre_training.py` tuples."""

    df = load_cache_manifest(cache_manifest, split=split)
    paths = [Path(p) for p in df["cache_path"].tolist()]
    if not paths:
        raise ValueError(f"no cached samples found for split={split}")

    def gen() -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.float32, np.ndarray]]:
        rng = np.random.default_rng(seed)
        while True:
            order = np.arange(len(paths))
            if shuffle:
                rng.shuffle(order)
            for idx in order:
                sample = load_cached_sample(paths[int(idx)])
                yield _as_supervised_tuple(sample, mode, rng)
            if not repeat:
                break

    signature = (
        tf.TensorSpec((FULL_NIGHT_SAMPLES, 1), tf.float32),
        tf.TensorSpec((EPOCHS_PER_NIGHT, N_SLEEP_CLASSES), tf.float32),
        tf.TensorSpec((EPOCHS_PER_NIGHT, 1), tf.bool),
        tf.TensorSpec((), tf.float32),
        tf.TensorSpec((N_DOMAIN_CLASSES,), tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=signature)
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 64), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def make_paired_fullnight_dataset(
    cache_manifest: Path,
    split: str,
    batch_size: int = 1,
    shuffle: bool = True,
    repeat: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create paired belt/radar full-night views for SSL."""

    df = load_cache_manifest(cache_manifest, split=split)
    paths = [Path(p) for p in df["cache_path"].tolist()]
    if not paths:
        raise ValueError(f"no cached samples found for split={split}")

    def gen() -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        while True:
            order = np.arange(len(paths))
            if shuffle:
                rng.shuffle(order)
            for idx in order:
                sample = load_cached_sample(paths[int(idx)])
                belt = augment_belt_view(sample["signal_respi"], rng)
                radar = simulate_radar_waveform(sample["signal_respi"], rng)
                yield belt, radar, sample["is_data"].astype(bool)
            if not repeat:
                break

    signature = (
        tf.TensorSpec((FULL_NIGHT_SAMPLES, 1), tf.float32),
        tf.TensorSpec((FULL_NIGHT_SAMPLES, 1), tf.float32),
        tf.TensorSpec((EPOCHS_PER_NIGHT, 1), tf.bool),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=signature)
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 64), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def make_ssl_chunk_dataset(
    cache_manifest: Path,
    split: str,
    batch_size: int = 32,
    chunk_epochs: int = 16,
    chunks_per_night: int = 8,
    shuffle: bool = True,
    repeat: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create smaller paired chunks for memory-light SSL experiments."""

    df = load_cache_manifest(cache_manifest, split=split)
    paths = [Path(p) for p in df["cache_path"].tolist()]
    if not paths:
        raise ValueError(f"no cached samples found for split={split}")
    chunk_samples = int(chunk_epochs * SAMPLES_PER_EPOCH)

    def gen() -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        while True:
            order = np.arange(len(paths))
            if shuffle:
                rng.shuffle(order)
            for idx in order:
                sample = load_cached_sample(paths[int(idx)])
                valid = np.where(sample["is_data"].reshape(-1))[0]
                if valid.size == 0:
                    continue
                max_start = max(0, min(int(valid.max()), EPOCHS_PER_NIGHT - chunk_epochs))
                for _ in range(chunks_per_night):
                    start_epoch = int(rng.integers(0, max_start + 1))
                    start = start_epoch * SAMPLES_PER_EPOCH
                    end = start + chunk_samples
                    clean = sample["signal_respi"][start:end]
                    if clean.shape[0] < chunk_samples:
                        clean = np.pad(clean, ((0, chunk_samples - clean.shape[0]), (0, 0)))
                    yield augment_belt_view(clean, rng), simulate_radar_waveform(clean, rng)[:chunk_samples]
            if not repeat:
                break

    signature = (
        tf.TensorSpec((chunk_samples, 1), tf.float32),
        tf.TensorSpec((chunk_samples, 1), tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=signature)
    if shuffle:
        ds = ds.shuffle(buffer_size=256, seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

