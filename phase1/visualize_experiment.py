"""Generate Phase 1B visual experiment reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .constants import N_SLEEP_CLASSES, SAMPLES_PER_EPOCH, SLEEP_STAGE_NAMES, TARGET_FS


np = None
pd = None
tf = None
plt = None
welch = None
Sleep_NET = None
load_cache_manifest = None
load_cached_sample = None
dominant_breath_rate_bpm = None
predict_one = None
simulate_radar_waveform = None


def _load_runtime_dependencies() -> None:
    """Load plotting/model dependencies only when a report is generated."""

    global np
    global pd
    global tf
    global plt
    global welch
    global Sleep_NET
    global load_cache_manifest
    global load_cached_sample
    global dominant_breath_rate_bpm
    global predict_one
    global simulate_radar_waveform

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt_module
        import numpy as np_module
        import pandas as pd_module
        import tensorflow as tf_module
        from scipy.signal import welch as welch_func

        from model_respi import Sleep_NET as SleepNetClass
        from .dataset import load_cache_manifest as load_manifest_func
        from .dataset import load_cached_sample as load_sample_func
        from .evaluate import dominant_breath_rate_bpm as breath_rate_func
        from .evaluate import predict_one as predict_one_func
        from .radar_simulator import simulate_radar_waveform as simulate_radar_func
    except ModuleNotFoundError as exc:
        missing = exc.name or "a required package"
        raise SystemExit(
            f"phase1.visualize_experiment requires {missing}. "
            "Run it inside the ResSleepNet training environment with the project requirements installed."
        ) from exc

    np = np_module
    pd = pd_module
    tf = tf_module
    plt = plt_module
    welch = welch_func
    Sleep_NET = SleepNetClass
    load_cache_manifest = load_manifest_func
    load_cached_sample = load_sample_func
    dominant_breath_rate_bpm = breath_rate_func
    predict_one = predict_one_func
    simulate_radar_waveform = simulate_radar_func


FIGURE_NAMES = (
    "training_curves.png",
    "ssl_curves.png",
    "confusion_matrix_pseudo_radar.png",
    "clean_vs_radar_metrics.png",
    "ahi_scatter.png",
    "hypnogram_examples.png",
    "radar_multiview_consistency.png",
    "signal_psd_examples.png",
)


def _load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {"_error": f"missing eval report: {path}"}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


def _metric(report: Dict[str, object], key: str) -> float:
    value = report.get(key, np.nan)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format_float(value: object, digits: int = 4) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(x):
        return "NA"
    return f"{x:.{digits}f}"


def _save_missing_figure(path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=14, weight="bold")
    ax.text(0.5, 0.42, message, ha="center", va="center", fontsize=10, wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_lines(
    df: Optional[pd.DataFrame],
    output_path: Path,
    title: str,
    groups: List[Tuple[str, List[str]]],
    missing_message: str,
) -> None:
    if df is None or df.empty:
        _save_missing_figure(output_path, title, missing_message)
        return

    x = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, 3.2 * len(groups)), squeeze=False)
    for ax, (ylabel, columns) in zip(axes[:, 0], groups):
        plotted = False
        for col in columns:
            if col in df.columns:
                ax.plot(x, df[col], marker="o", linewidth=1.6, markersize=3, label=col)
                plotted = True
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        if plotted:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "required columns missing", ha="center", va="center")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_training_curves(train_log: Optional[Path], output_path: Path) -> None:
    df = _read_csv(train_log)
    _plot_lines(
        df,
        output_path,
        "Transfer Training Curves",
        [
            ("loss", ["train_loss", "val_loss", "val_sleep_loss", "val_ahi_loss", "val_domain_loss"]),
            ("sleep accuracy", ["train_sleep_accuracy", "val_sleep_accuracy"]),
        ],
        f"train log not found: {train_log}",
    )


def plot_ssl_curves(ssl_log: Optional[Path], output_path: Path) -> None:
    df = _read_csv(ssl_log)
    _plot_lines(
        df,
        output_path,
        "Chunk SSL Curves",
        [
            (
                "loss",
                [
                    "train_loss",
                    "train_contrast_loss",
                    "train_alignment_loss",
                    "train_reconstruction_loss",
                    "val_loss",
                ],
            )
        ],
        f"SSL log not found: {ssl_log}",
    )


def plot_confusion_matrix(report: Dict[str, object], output_path: Path) -> None:
    matrix = report.get("confusion_matrix")
    if matrix is None:
        matrix = report.get("radar_confusion_matrix")
    if matrix is None:
        _save_missing_figure(
            output_path,
            "Pseudo-Radar Confusion Matrix",
            "eval report does not contain confusion_matrix",
        )
        return
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.shape != (N_SLEEP_CLASSES, N_SLEEP_CLASSES):
        _save_missing_figure(
            output_path,
            "Pseudo-Radar Confusion Matrix",
            f"unexpected matrix shape: {arr.shape}",
        )
        return

    row_sum = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sum
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(N_SLEEP_CLASSES), SLEEP_STAGE_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(N_SLEEP_CLASSES), SLEEP_STAGE_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Pseudo-Radar Confusion Matrix")
    for i in range(N_SLEEP_CLASSES):
        for j in range(N_SLEEP_CLASSES):
            ax.text(
                j,
                i,
                f"{int(arr[i, j])}\n{norm[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if norm[i, j] > 0.55 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalized")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_clean_vs_radar_metrics(report: Dict[str, object], output_path: Path) -> None:
    sleep_keys = ("sleep_accuracy", "sleep_macro_f1", "sleep_kappa")
    ahi_keys = ("ahi_mae", "ahi_rmse", "ahi_corr")
    radar_sleep = [_metric(report, f"radar_{k}") if f"radar_{k}" in report else _metric(report, k) for k in sleep_keys]
    clean_sleep = [_metric(report, f"clean_{k}") for k in sleep_keys]
    radar_ahi = [_metric(report, f"radar_{k}") if f"radar_{k}" in report else _metric(report, k) for k in ahi_keys]
    clean_ahi = [_metric(report, f"clean_{k}") for k in ahi_keys]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(sleep_keys))
    width = 0.36
    axes[0].bar(x - width / 2, clean_sleep, width, label="clean belt")
    axes[0].bar(x + width / 2, radar_sleep, width, label="pseudo-radar")
    axes[0].set_xticks(x, ["accuracy", "macro-F1", "kappa"], rotation=20)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Sleep Metrics")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    x2 = np.arange(len(ahi_keys))
    axes[1].bar(x2 - width / 2, clean_ahi, width, label="clean belt")
    axes[1].bar(x2 + width / 2, radar_ahi, width, label="pseudo-radar")
    axes[1].set_xticks(x2, ["MAE", "RMSE", "corr"], rotation=20)
    axes[1].set_title("AHI Metrics")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend()

    fig.suptitle("Clean Belt vs Pseudo-Radar Metrics")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _stage_disagreement(view_stages: np.ndarray) -> float:
    if view_stages.shape[0] <= 1 or view_stages.shape[1] == 0:
        return float("nan")
    disagreements = []
    for col in view_stages.T:
        counts = np.bincount(col.astype(np.int64), minlength=N_SLEEP_CLASSES)
        disagreements.append(1.0 - float(np.max(counts)) / float(view_stages.shape[0]))
    return float(np.mean(disagreements))


def collect_predictions(
    cache_manifest: Path,
    weights: str,
    split: str,
    n_kernel: int,
    radar_views: int,
    max_nights: int,
    example_nights: int,
    seed: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    df = load_cache_manifest(cache_manifest, split=split)
    if max_nights > 0:
        df = df.head(max_nights)
    if df.empty:
        raise ValueError(f"no cached samples found for split={split}")

    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    model = Sleep_NET(n_kernel=n_kernel)
    model.load_weights(weights)

    ahi_true: List[float] = []
    clean_ahi_pred: List[float] = []
    radar_ahi_pred: List[float] = []
    radar_ahi_std: List[float] = []
    mean_prob_std: List[float] = []
    stage_disagreement: List[float] = []
    breath_rate_errors: List[float] = []
    radar_pred_counts = np.zeros(N_SLEEP_CLASSES, dtype=np.int64)
    examples: List[Dict[str, object]] = []
    psd_examples: List[Dict[str, np.ndarray]] = []

    for _, row in df.iterrows():
        sample = load_cached_sample(Path(row["cache_path"]))
        mask = sample["is_data"].reshape(-1).astype(bool)
        if not np.any(mask):
            continue
        valid_samples = int(mask.sum()) * SAMPLES_PER_EPOCH
        true_stage = np.argmax(sample["sleep_label"], axis=-1)
        clean = sample["signal_respi"]
        clean_probs, clean_ahi = predict_one(model, clean)
        clean_stage = np.argmax(clean_probs, axis=-1)
        clean_bpm = dominant_breath_rate_bpm(clean[:valid_samples])

        view_probs = []
        view_ahi = []
        first_radar = None
        for view_idx in range(radar_views):
            radar = simulate_radar_waveform(clean, rng)
            if view_idx == 0:
                first_radar = radar
            pred_probs, pred_ahi = predict_one(model, radar)
            view_probs.append(pred_probs)
            view_ahi.append(pred_ahi)
            radar_bpm = dominant_breath_rate_bpm(radar[:valid_samples])
            if np.isfinite(clean_bpm) and np.isfinite(radar_bpm):
                breath_rate_errors.append(abs(clean_bpm - radar_bpm))

        probs = np.stack(view_probs, axis=0)
        mean_probs = np.mean(probs, axis=0)
        radar_stage = np.argmax(mean_probs, axis=-1)
        view_stages = np.argmax(probs[:, mask, :], axis=-1)
        radar_pred_counts += np.bincount(radar_stage[mask], minlength=N_SLEEP_CLASSES)

        ahi_true.append(float(sample["AHI"].reshape(-1)[0]))
        clean_ahi_pred.append(float(clean_ahi))
        radar_ahi_pred.append(float(np.mean(view_ahi)))
        radar_ahi_std.append(float(np.std(view_ahi)))
        mean_prob_std.append(float(np.mean(np.std(probs[:, mask, :], axis=0))))
        stage_disagreement.append(_stage_disagreement(view_stages))

        if len(examples) < example_nights:
            examples.append(
                {
                    "title": f"{row.get('cohort', '')}-{row.get('nsrrid', '')}",
                    "mask": mask.copy(),
                    "true_stage": true_stage.copy(),
                    "clean_stage": clean_stage.copy(),
                    "radar_stage": radar_stage.copy(),
                }
            )
        if first_radar is not None and len(psd_examples) < example_nights:
            psd_examples.append(
                {
                    "title": f"{row.get('cohort', '')}-{row.get('nsrrid', '')}",
                    "clean": clean[:valid_samples].reshape(-1).copy(),
                    "radar": first_radar[:valid_samples].reshape(-1).copy(),
                }
            )

    total_pred = max(int(radar_pred_counts.sum()), 1)
    return {
        "nights": len(ahi_true),
        "ahi_true": np.asarray(ahi_true, dtype=np.float32),
        "clean_ahi_pred": np.asarray(clean_ahi_pred, dtype=np.float32),
        "radar_ahi_pred": np.asarray(radar_ahi_pred, dtype=np.float32),
        "radar_ahi_std": np.asarray(radar_ahi_std, dtype=np.float32),
        "mean_prob_std": np.asarray(mean_prob_std, dtype=np.float32),
        "stage_disagreement": np.asarray(stage_disagreement, dtype=np.float32),
        "breath_rate_errors": np.asarray(breath_rate_errors, dtype=np.float32),
        "prediction_dominance": float(np.max(radar_pred_counts) / total_pred),
        "examples": examples,
        "psd_examples": psd_examples,
    }


def plot_ahi_scatter(predictions: Optional[Dict[str, object]], output_path: Path) -> None:
    if not predictions or int(predictions.get("nights", 0)) == 0:
        _save_missing_figure(output_path, "AHI Scatter", "no prediction samples available")
        return
    y_true = predictions["ahi_true"]
    clean = predictions["clean_ahi_pred"]
    radar = predictions["radar_ahi_pred"]
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    ax.scatter(y_true, clean, label="clean belt", alpha=0.75, s=26)
    ax.scatter(y_true, radar, label="pseudo-radar", alpha=0.75, s=26)
    finite = np.concatenate([np.asarray(y_true), np.asarray(clean), np.asarray(radar)])
    finite = finite[np.isfinite(finite)]
    max_value = float(np.max(finite)) if finite.size else 1.0
    max_value = max(max_value, 1.0)
    ax.plot([0, max_value], [0, max_value], color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("True AHI")
    ax.set_ylabel("Predicted AHI")
    ax.set_title("AHI Prediction Scatter")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_hypnogram_examples(predictions: Optional[Dict[str, object]], output_path: Path) -> None:
    examples = [] if not predictions else predictions.get("examples", [])
    if not examples:
        _save_missing_figure(output_path, "Hypnogram Examples", "no example predictions available")
        return
    fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2.8 * len(examples)), squeeze=False)
    for ax, example in zip(axes[:, 0], examples):
        mask = np.asarray(example["mask"]).astype(bool)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        ax.step(idx, np.asarray(example["true_stage"])[idx], where="post", label="true", linewidth=1.8)
        ax.step(idx, np.asarray(example["clean_stage"])[idx], where="post", label="clean", linewidth=1.1)
        ax.step(idx, np.asarray(example["radar_stage"])[idx], where="post", label="radar", linewidth=1.1)
        ax.set_title(str(example["title"]))
        ax.set_yticks(range(N_SLEEP_CLASSES), SLEEP_STAGE_NAMES)
        ax.set_xlabel("epoch")
        ax.set_ylabel("stage")
        ax.grid(True, alpha=0.2)
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.suptitle("Hypnogram Examples")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_multiview_consistency(predictions: Optional[Dict[str, object]], output_path: Path) -> None:
    if not predictions or int(predictions.get("nights", 0)) == 0:
        _save_missing_figure(
            output_path,
            "Radar Multi-View Consistency",
            "no multi-view prediction samples available",
        )
        return
    prob_std = np.asarray(predictions["mean_prob_std"], dtype=np.float32)
    ahi_std = np.asarray(predictions["radar_ahi_std"], dtype=np.float32)
    disagreement = np.asarray(predictions["stage_disagreement"], dtype=np.float32)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].hist(prob_std[np.isfinite(prob_std)], bins=20, color="#4c78a8")
    axes[0].set_title("Probability Std")
    axes[0].set_xlabel("mean std")
    axes[1].hist(ahi_std[np.isfinite(ahi_std)], bins=20, color="#f58518")
    axes[1].set_title("AHI Std")
    axes[1].set_xlabel("std across views")
    axes[2].hist(disagreement[np.isfinite(disagreement)], bins=20, color="#54a24b")
    axes[2].set_title("Stage Disagreement")
    axes[2].set_xlabel("fraction")
    for ax in axes:
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Pseudo-Radar Multi-View Consistency")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_signal_psd_examples(predictions: Optional[Dict[str, object]], output_path: Path) -> None:
    examples = [] if not predictions else predictions.get("psd_examples", [])
    if not examples:
        _save_missing_figure(output_path, "Signal PSD Examples", "no signal examples available")
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for example in examples:
        clean = np.asarray(example["clean"], dtype=np.float32)
        radar = np.asarray(example["radar"], dtype=np.float32)
        if clean.size < int(TARGET_FS * 60) or radar.size < int(TARGET_FS * 60):
            continue
        nperseg = min(clean.size, int(TARGET_FS * 120))
        f_clean, p_clean = welch(clean, fs=TARGET_FS, nperseg=nperseg)
        f_radar, p_radar = welch(radar, fs=TARGET_FS, nperseg=nperseg)
        band_clean = (f_clean >= 0.02) & (f_clean <= 1.2)
        band_radar = (f_radar >= 0.02) & (f_radar <= 1.2)
        ax.semilogy(f_clean[band_clean], p_clean[band_clean], alpha=0.65, linewidth=1.2, label=f"{example['title']} clean")
        ax.semilogy(f_radar[band_radar], p_radar[band_radar], alpha=0.65, linewidth=1.2, linestyle="--", label=f"{example['title']} radar")
    ax.axvspan(0.08, 0.7, color="#72b7b2", alpha=0.12, label="breath-rate QC band")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title("Clean Belt vs Pseudo-Radar PSD Examples")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _log_status(path: Optional[Path]) -> Dict[str, object]:
    df = _read_csv(path)
    if df is None or df.empty:
        return {"exists": False}
    status: Dict[str, object] = {
        "exists": True,
        "epochs": int(df["epoch"].max()) if "epoch" in df.columns else int(len(df)),
    }
    for col in ("steps_per_epoch", "val_steps", "batch_size", "chunk_epochs", "chunks_per_night"):
        if col in df.columns:
            status[col] = df[col].iloc[-1]
    if "nan_or_inf" in df.columns:
        status["nan_or_inf"] = bool(np.any(df["nan_or_inf"].astype(int) != 0))
    else:
        numeric = df.select_dtypes(include=[np.number])
        status["nan_or_inf"] = bool(not np.all(np.isfinite(numeric.to_numpy()))) if not numeric.empty else False
    return status


def _manifest_counts(cache_manifest: Path) -> Dict[str, int]:
    if not cache_manifest.exists():
        return {}
    df = pd.read_csv(cache_manifest)
    if "preprocess_ok" in df.columns:
        df = df[df["preprocess_ok"].astype(bool)]
    if "split" not in df.columns:
        return {"all": int(len(df))}
    counts = df["split"].value_counts(dropna=False).to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def _report_has_nonfinite(report: Dict[str, object]) -> bool:
    values: List[float] = []

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, (int, float)):
            values.append(float(value))

    visit(report)
    return bool(values and not np.all(np.isfinite(values)))


def _collapse_status(report: Dict[str, object], predictions: Optional[Dict[str, object]]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    macro_f1 = _metric(report, "radar_sleep_macro_f1") if "radar_sleep_macro_f1" in report else _metric(report, "sleep_macro_f1")
    if np.isfinite(macro_f1) and macro_f1 < 0.15:
        reasons.append(f"radar macro-F1 is very low ({macro_f1:.4f})")
    matrix = report.get("confusion_matrix")
    if matrix is not None:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.size > 0 and np.sum(arr) > 0:
            pred_frac = np.max(arr.sum(axis=0)) / np.sum(arr)
            if pred_frac >= 0.9:
                reasons.append(f"one predicted class dominates {pred_frac:.1%} of epochs")
    if predictions:
        dominance = float(predictions.get("prediction_dominance", np.nan))
        if np.isfinite(dominance) and dominance >= 0.9:
            reasons.append(f"sampled predictions are dominated by one class ({dominance:.1%})")
    return bool(reasons), reasons


def _should_enter_medium(
    report: Dict[str, object],
    train_status: Dict[str, object],
    ssl_status: Dict[str, object],
    collapse: bool,
    oom_status: str,
) -> Tuple[bool, List[str]]:
    blockers: List[str] = []
    if train_status.get("nan_or_inf") or ssl_status.get("nan_or_inf") or _report_has_nonfinite(report):
        blockers.append("NaN/Inf detected in logs or eval report")
    if oom_status == "yes":
        blockers.append("OOM was reported")
    if collapse:
        blockers.append("model collapse signs detected")
    view_std = _metric(report, "mean_prediction_probability_std")
    if np.isfinite(view_std) and view_std > 0.08:
        blockers.append(f"multi-view probability std is high ({view_std:.4f})")
    breath_error = _metric(report, "mean_breath_rate_abs_error_bpm")
    if np.isfinite(breath_error) and breath_error > 3.0:
        blockers.append(f"breath-rate QC error is high ({breath_error:.2f} bpm)")
    required = ("radar_sleep_accuracy", "radar_sleep_macro_f1", "radar_sleep_kappa")
    for key in required:
        value = _metric(report, key)
        if not np.isfinite(value):
            blockers.append(f"missing finite metric: {key}")
    return not blockers, blockers


def write_summary(
    output_path: Path,
    run_kind: str,
    eval_report: Path,
    train_log: Optional[Path],
    ssl_log: Optional[Path],
    cache_manifest: Path,
    weights: str,
    report: Dict[str, object],
    predictions: Optional[Dict[str, object]],
    prediction_error: Optional[str],
    figure_paths: Iterable[Path],
    oom_status: str,
    summary_notes: Iterable[str],
    force_no_medium: bool,
) -> bool:
    manifest_counts = _manifest_counts(cache_manifest)
    train_status = _log_status(train_log)
    ssl_status = _log_status(ssl_log)
    collapse, collapse_reasons = _collapse_status(report, predictions)
    enter_medium, blockers = _should_enter_medium(report, train_status, ssl_status, collapse, oom_status)
    if force_no_medium:
        enter_medium = False
        blockers.append("manual hold: do not enter medium/full from this pilot baseline")

    lines = [
        "# Phase 1B Visual Experiment Summary",
        "",
        f"- Run kind: {run_kind}",
        "- Scope statement: this run is a pilot visual run, not full Phase 1B training.",
        f"- Eval report: `{eval_report}`",
        f"- Train log: `{train_log}`",
        f"- SSL log: `{ssl_log}`",
        f"- Cache manifest: `{cache_manifest}`",
        f"- Best checkpoint: `{weights}`",
        f"- Cache split nights: {manifest_counts}",
        f"- Analyzed nights for sampled visual diagnostics: {0 if predictions is None else int(predictions.get('nights', 0))}",
        "",
        "## Training Configuration",
        "",
        f"- SSL log found: {bool(ssl_status.get('exists'))}",
        f"- SSL epochs: {ssl_status.get('epochs', 'NA')}",
        f"- SSL steps per epoch: {ssl_status.get('steps_per_epoch', 'NA')}",
        f"- SSL batch size: {ssl_status.get('batch_size', 'NA')}",
        f"- SSL chunk epochs: {ssl_status.get('chunk_epochs', 'NA')}",
        f"- Transfer log found: {bool(train_status.get('exists'))}",
        f"- Transfer epochs: {train_status.get('epochs', 'NA')}",
        f"- Transfer steps per epoch: {train_status.get('steps_per_epoch', 'NA')}",
        f"- Transfer batch size: {train_status.get('batch_size', 'NA')}",
        "",
        "## Key Metrics",
        "",
        "| Metric | Pseudo-radar | Clean belt |",
        "|---|---:|---:|",
        f"| Sleep accuracy | {_format_float(_metric(report, 'radar_sleep_accuracy'))} | {_format_float(_metric(report, 'clean_sleep_accuracy'))} |",
        f"| Macro-F1 | {_format_float(_metric(report, 'radar_sleep_macro_f1'))} | {_format_float(_metric(report, 'clean_sleep_macro_f1'))} |",
        f"| Cohen kappa | {_format_float(_metric(report, 'radar_sleep_kappa'))} | {_format_float(_metric(report, 'clean_sleep_kappa'))} |",
        f"| AHI MAE | {_format_float(_metric(report, 'radar_ahi_mae'))} | {_format_float(_metric(report, 'clean_ahi_mae'))} |",
        f"| AHI RMSE | {_format_float(_metric(report, 'radar_ahi_rmse'))} | {_format_float(_metric(report, 'clean_ahi_rmse'))} |",
        f"| AHI corr | {_format_float(_metric(report, 'radar_ahi_corr'))} | {_format_float(_metric(report, 'clean_ahi_corr'))} |",
        "",
        "## Stability And QC",
        "",
        f"- Multi-view probability std: {_format_float(_metric(report, 'mean_prediction_probability_std'))}",
        f"- Breath-rate absolute error bpm: {_format_float(_metric(report, 'mean_breath_rate_abs_error_bpm'))}",
        f"- NaN/Inf detected: {bool(train_status.get('nan_or_inf')) or bool(ssl_status.get('nan_or_inf')) or _report_has_nonfinite(report)}",
        f"- OOM status: {oom_status}",
        f"- Model collapse signs: {'yes' if collapse else 'no'}",
    ]
    if collapse_reasons:
        lines.extend([f"- Collapse reason: {reason}" for reason in collapse_reasons])
    if prediction_error:
        lines.append(f"- Prediction diagnostics error: {prediction_error}")
    lines.extend(
        [
            f"- Recommend entering medium run: {'yes' if enter_medium else 'no'}",
        ]
    )
    if blockers:
        lines.extend([f"- Medium blocker: {blocker}" for blocker in blockers])

    notes = list(summary_notes)
    if notes:
        lines.extend(["", "## Pilot Interpretation", ""])
        lines.extend([f"- {note}" for note in notes])

    lines.extend(["", "## Generated Figures", ""])
    for path in figure_paths:
        lines.append(f"- `{path}`")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return enter_medium


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 1B visual experiment report.")
    parser.add_argument("--eval-report", required=True, type=Path)
    parser.add_argument("--train-log", default=None, type=Path)
    parser.add_argument("--ssl-log", default=None, type=Path)
    parser.add_argument("--cache-manifest", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=str)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-kernel", default=9, type=int)
    parser.add_argument("--radar-views", default=8, type=int)
    parser.add_argument("--max-nights", default=0, type=int)
    parser.add_argument("--example-nights", default=3, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--run-kind", default="pilot visual run")
    parser.add_argument("--oom-status", choices=["no", "yes", "unknown"], default="no")
    parser.add_argument("--summary-note", action="append", default=[])
    parser.add_argument("--force-no-medium", action="store_true")
    args = parser.parse_args()

    _load_runtime_dependencies()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = _load_json(args.eval_report)
    prediction_error = None
    predictions: Optional[Dict[str, object]] = None
    try:
        predictions = collect_predictions(
            cache_manifest=args.cache_manifest,
            weights=args.weights,
            split=args.split,
            n_kernel=args.n_kernel,
            radar_views=args.radar_views,
            max_nights=args.max_nights,
            example_nights=args.example_nights,
            seed=args.seed,
        )
    except Exception as exc:
        prediction_error = str(exc)

    figure_paths = [args.output_dir / name for name in FIGURE_NAMES]
    plot_training_curves(args.train_log, args.output_dir / "training_curves.png")
    plot_ssl_curves(args.ssl_log, args.output_dir / "ssl_curves.png")
    plot_confusion_matrix(report, args.output_dir / "confusion_matrix_pseudo_radar.png")
    plot_clean_vs_radar_metrics(report, args.output_dir / "clean_vs_radar_metrics.png")
    plot_ahi_scatter(predictions, args.output_dir / "ahi_scatter.png")
    plot_hypnogram_examples(predictions, args.output_dir / "hypnogram_examples.png")
    plot_multiview_consistency(predictions, args.output_dir / "radar_multiview_consistency.png")
    plot_signal_psd_examples(predictions, args.output_dir / "signal_psd_examples.png")

    summary_path = args.output_dir / "summary.md"
    enter_medium = write_summary(
        output_path=summary_path,
        run_kind=args.run_kind,
        eval_report=args.eval_report,
        train_log=args.train_log,
        ssl_log=args.ssl_log,
        cache_manifest=args.cache_manifest,
        weights=args.weights,
        report=report,
        predictions=predictions,
        prediction_error=prediction_error,
        figure_paths=figure_paths,
        oom_status=args.oom_status,
        summary_notes=args.summary_note,
        force_no_medium=args.force_no_medium,
    )
    print(f"wrote figures to {args.output_dir}")
    print(f"wrote summary to {summary_path}")
    print(f"recommend_medium_run={str(enter_medium).lower()}")


if __name__ == "__main__":
    main()
