"""Evaluation and quality-control reports for Phase 1 checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from scipy.signal import welch
from sklearn import metrics

from model_respi import Sleep_NET
from .constants import N_SLEEP_CLASSES, SAMPLES_PER_EPOCH, TARGET_FS
from .dataset import load_cache_manifest, load_cached_sample
from .radar_simulator import simulate_radar_waveform


def _sleep_metrics(prefix: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    if y_true.size == 0:
        accuracy = macro_f1 = kappa = float("nan")
        confusion = []
    else:
        accuracy = float(metrics.accuracy_score(y_true, y_pred))
        macro_f1 = float(metrics.f1_score(y_true, y_pred, average="macro", zero_division=0))
        kappa = float(metrics.cohen_kappa_score(y_true, y_pred))
        confusion = metrics.confusion_matrix(
            y_true, y_pred, labels=list(range(N_SLEEP_CLASSES))
        ).tolist()
    return {
        f"{prefix}sleep_accuracy": accuracy,
        f"{prefix}sleep_macro_f1": macro_f1,
        f"{prefix}sleep_kappa": kappa,
        f"{prefix}confusion_matrix": confusion,
    }


def _ahi_metrics(prefix: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.size == 0:
        return {
            f"{prefix}ahi_mae": float("nan"),
            f"{prefix}ahi_rmse": float("nan"),
            f"{prefix}ahi_corr": float("nan"),
        }
    corr = float("nan")
    if y_true.size > 1 and np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {
        f"{prefix}ahi_mae": float(np.mean(np.abs(y_true - y_pred))),
        f"{prefix}ahi_rmse": float(np.sqrt(np.mean(np.square(y_true - y_pred)))),
        f"{prefix}ahi_corr": corr,
    }


def dominant_breath_rate_bpm(x: np.ndarray, fs: float = TARGET_FS) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size < int(fs * 60):
        return float("nan")
    freqs, power = welch(x, fs=fs, nperseg=min(x.size, int(fs * 120)))
    band = (freqs >= 0.08) & (freqs <= 0.7)
    if not np.any(band):
        return float("nan")
    idx = np.argmax(power[band])
    return float(freqs[band][idx] * 60.0)


def predict_one(model: Sleep_NET, x: np.ndarray) -> Tuple[np.ndarray, float]:
    sleep_pred, ahi_pred, _ = model(x[np.newaxis, ...], training=False)
    return np.asarray(sleep_pred[0], dtype=np.float32), float(np.asarray(ahi_pred).reshape(-1)[0])


def evaluate_checkpoint(
    cache_manifest: Path,
    weights: str,
    split: str,
    output_json: Path,
    n_kernel: int,
    radar_views: int,
    max_nights: int,
    seed: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    df = load_cache_manifest(cache_manifest, split=split)
    if max_nights > 0:
        df = df.head(max_nights)
    if df.empty:
        raise ValueError(f"no cached samples found for split={split}")

    model = Sleep_NET(n_kernel=n_kernel)
    model.load_weights(weights)

    y_true_all: List[np.ndarray] = []
    radar_y_pred_all: List[np.ndarray] = []
    clean_y_pred_all: List[np.ndarray] = []
    ahi_true: List[float] = []
    radar_ahi_pred: List[float] = []
    clean_ahi_pred: List[float] = []
    consistency_std: List[float] = []
    breath_rate_errors: List[float] = []

    for _, row in df.iterrows():
        sample = load_cached_sample(Path(row["cache_path"]))
        mask = sample["is_data"].reshape(-1)
        true_stage = np.argmax(sample["sleep_label"], axis=-1)
        clean = sample["signal_respi"]
        clean_bpm = dominant_breath_rate_bpm(clean[: int(mask.sum()) * SAMPLES_PER_EPOCH])
        clean_probs, clean_ahi = predict_one(model, clean)
        clean_stage = np.argmax(clean_probs, axis=-1)

        view_probs = []
        view_ahi = []
        for _ in range(radar_views):
            radar = simulate_radar_waveform(clean, rng)
            pred_probs, pred_ahi = predict_one(model, radar)
            view_probs.append(pred_probs)
            view_ahi.append(pred_ahi)
            radar_bpm = dominant_breath_rate_bpm(radar[: int(mask.sum()) * SAMPLES_PER_EPOCH])
            if np.isfinite(clean_bpm) and np.isfinite(radar_bpm):
                breath_rate_errors.append(abs(clean_bpm - radar_bpm))

        probs = np.stack(view_probs, axis=0)
        mean_probs = np.mean(probs, axis=0)
        pred_stage = np.argmax(mean_probs, axis=-1)
        if np.any(mask):
            y_true_all.append(true_stage[mask])
            radar_y_pred_all.append(pred_stage[mask])
            clean_y_pred_all.append(clean_stage[mask])
            consistency_std.append(float(np.mean(np.std(probs[:, mask, :], axis=0))))
        ahi_true.append(float(sample["AHI"].reshape(-1)[0]))
        radar_ahi_pred.append(float(np.mean(view_ahi)))
        clean_ahi_pred.append(float(clean_ahi))

    y_true = np.concatenate(y_true_all) if y_true_all else np.asarray([], dtype=np.int64)
    radar_y_pred = (
        np.concatenate(radar_y_pred_all) if radar_y_pred_all else np.asarray([], dtype=np.int64)
    )
    clean_y_pred = (
        np.concatenate(clean_y_pred_all) if clean_y_pred_all else np.asarray([], dtype=np.int64)
    )
    ahi_true_arr = np.asarray(ahi_true, dtype=np.float32)
    radar_ahi_pred_arr = np.asarray(radar_ahi_pred, dtype=np.float32)
    clean_ahi_pred_arr = np.asarray(clean_ahi_pred, dtype=np.float32)

    report: Dict[str, object] = {
        "split": split,
        "n_nights": int(len(df)),
        "radar_views": int(radar_views),
        "mean_prediction_probability_std": float(np.mean(consistency_std))
        if consistency_std
        else float("nan"),
        "mean_breath_rate_abs_error_bpm": float(np.mean(breath_rate_errors))
        if breath_rate_errors
        else float("nan"),
    }
    report.update(_sleep_metrics("", y_true, radar_y_pred))
    report.update(_ahi_metrics("", ahi_true_arr, radar_ahi_pred_arr))
    report.update(_sleep_metrics("clean_", y_true, clean_y_pred))
    report.update(_ahi_metrics("clean_", ahi_true_arr, clean_ahi_pred_arr))
    report["radar_sleep_accuracy"] = report["sleep_accuracy"]
    report["radar_sleep_macro_f1"] = report["sleep_macro_f1"]
    report["radar_sleep_kappa"] = report["sleep_kappa"]
    report["radar_ahi_mae"] = report["ahi_mae"]
    report["radar_ahi_rmse"] = report["ahi_rmse"]
    report["radar_ahi_corr"] = report["ahi_corr"]
    report["clean_minus_radar_sleep_accuracy"] = (
        float(report["clean_sleep_accuracy"] - report["sleep_accuracy"])
        if np.isfinite(report["clean_sleep_accuracy"]) and np.isfinite(report["sleep_accuracy"])
        else float("nan")
    )
    report["clean_minus_radar_ahi_mae"] = (
        float(report["clean_ahi_mae"] - report["ahi_mae"])
        if np.isfinite(report["clean_ahi_mae"]) and np.isfinite(report["ahi_mae"])
        else float("nan")
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 pseudo-radar checkpoint.")
    parser.add_argument("--cache-manifest", default="phase1_cache/cache_manifest.csv", type=Path)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-json", default="phase1_runs/eval_report.json", type=Path)
    parser.add_argument("--n-kernel", default=9, type=int)
    parser.add_argument("--radar-views", default=4, type=int)
    parser.add_argument("--max-nights", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    report = evaluate_checkpoint(
        cache_manifest=args.cache_manifest,
        weights=args.weights,
        split=args.split,
        output_json=args.output_json,
        n_kernel=args.n_kernel,
        radar_views=args.radar_views,
        max_nights=args.max_nights,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
