"""Acceptance checks for the Phase 1 SHHS-to-pseudo-radar workflow."""

from __future__ import annotations

import argparse
import json
import platform
import py_compile
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import welch

from .constants import (
    EPOCHS_PER_NIGHT,
    FULL_NIGHT_SAMPLES,
    N_DOMAIN_CLASSES,
    N_SLEEP_CLASSES,
    SAMPLES_PER_EPOCH,
    TARGET_FS,
)
from .preprocess import preprocess_night
from .radar_simulator import simulate_radar_waveform
from .shhs_manifest import build_manifest, map_sleep_stages, parse_sleep_stages


PASS = "pass"
FAIL = "fail"
SKIP = "skip"


@dataclass
class CheckResult:
    name: str
    status: str
    details: Dict[str, Any]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _result(name: str, status: str, details: Dict[str, Any]) -> CheckResult:
    return CheckResult(name=name, status=status, details=_json_safe(details))


def _safe_check(name: str, fn: Callable[[], CheckResult]) -> CheckResult:
    try:
        return fn()
    except Exception as exc:  # pragma: no cover - this is the reporting boundary.
        return _result(
            name,
            FAIL,
            {
                "error": str(exc),
                "traceback": traceback.format_exc(limit=12),
            },
        )


def _bool_mask(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin(("true", "1", "yes"))


def _load_npz_sample(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as data:
        return {
            "signal_respi": data["signal_respi"],
            "is_data": data["is_data"],
            "sleep_label": data["sleep_label"],
            "sleep_label_int": data["sleep_label_int"],
            "AHI": data["AHI"],
            "domain_label": data["domain_label"],
        }


def _existing_weight_prefix(prefix: str) -> bool:
    path = Path(prefix)
    return path.exists() or path.with_suffix(".index").exists()


def _dominant_breath_rate_bpm(x: np.ndarray, fs: float = TARGET_FS) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size < int(fs * 60):
        return float("nan")
    freqs, power = welch(x, fs=fs, nperseg=min(x.size, int(fs * 120)))
    band = (freqs >= 0.08) & (freqs <= 0.7)
    if not np.any(band):
        return float("nan")
    idx = int(np.argmax(power[band]))
    return float(freqs[band][idx] * 60.0)


def _read_cache_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "preprocess_ok" in df.columns:
        df = df[_bool_mask(df["preprocess_ok"])]
    if "cache_path" in df.columns:
        df = df[df["cache_path"].fillna("").astype(str).str.len() > 0]
    return df.reset_index(drop=True)


def prepare_smoke_data(args: argparse.Namespace) -> CheckResult:
    manifest = build_manifest(
        data_root=args.data_root,
        cohorts=args.cohorts,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
        limit=args.manifest_limit_per_cohort,
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.manifest, index=False)

    if manifest.empty:
        raise ValueError("manifest builder returned no rows")
    usable = manifest[_bool_mask(manifest["has_required_inputs"])]
    if usable.empty:
        raise ValueError("manifest has no rows with has_required_inputs=True")

    selected_frames = []
    for split in ("train", "val", "test"):
        split_df = usable[usable["split"] == split].head(args.nights_per_split)
        if not split_df.empty:
            selected_frames.append(split_df)
    if not selected_frames:
        selected_frames.append(usable.head(args.nights_per_split))
    selected = pd.concat(selected_frames, axis=0).drop_duplicates(["cohort", "nsrrid"])

    rows: List[Dict[str, Any]] = []
    for _, row in selected.iterrows():
        record = row.to_dict()
        try:
            record.update(preprocess_night(row, args.cache_dir, overwrite=args.overwrite_smoke_cache))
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

    cache_df = pd.DataFrame(rows)
    args.cache_manifest.parent.mkdir(parents=True, exist_ok=True)
    cache_df.to_csv(args.cache_manifest, index=False)
    ok_mask = _bool_mask(cache_df["preprocess_ok"]) if "preprocess_ok" in cache_df else pd.Series([])
    return _result(
        "prepare_smoke_data",
        PASS if bool(ok_mask.any()) else FAIL,
        {
            "manifest": args.manifest,
            "cache_manifest": args.cache_manifest,
            "manifest_rows": len(manifest),
            "manifest_usable_rows": int(len(usable)),
            "selected_rows": len(selected),
            "preprocess_ok": int(ok_mask.sum()) if len(ok_mask) else 0,
            "split_counts": selected["split"].value_counts(dropna=False).to_dict(),
        },
    )


def check_py_compile(args: argparse.Namespace) -> CheckResult:
    files = sorted((Path("phase1")).glob("*.py")) + [Path("model_respi.py")]
    compiled = []
    for path in files:
        py_compile.compile(str(path), doraise=True)
        compiled.append(str(path))
    return _result("py_compile", PASS, {"compiled_files": compiled})


def check_data_layout(args: argparse.Namespace) -> CheckResult:
    data_root = args.data_root
    edf_counts = {}
    nsrr_counts = {}
    profusion_counts = {}
    for cohort in args.cohorts:
        edf_counts[cohort] = len(list((data_root / "polysomnography" / "edfs" / cohort).glob("*.edf")))
        nsrr_counts[cohort] = len(
            list(
                (
                    data_root
                    / "polysomnography"
                    / "annotations-events-nsrr"
                    / cohort
                ).glob("*.xml")
            )
        )
        profusion_counts[cohort] = len(
            list(
                (
                    data_root
                    / "polysomnography"
                    / "annotations-events-profusion"
                    / cohort
                ).glob("*.xml")
            )
        )
    dataset_files = sorted(str(p) for p in (data_root / "datasets").glob("*.csv"))
    status = PASS if any(edf_counts.values()) and dataset_files else FAIL
    return _result(
        "data_layout",
        status,
        {
            "data_root": data_root,
            "edf_counts": edf_counts,
            "nsrr_xml_counts": nsrr_counts,
            "profusion_xml_counts": profusion_counts,
            "dataset_csv_files": dataset_files,
        },
    )


def check_checkpoint(args: argparse.Namespace) -> CheckResult:
    exists = _existing_weight_prefix(args.init_weights)
    return _result(
        "checkpoint_files",
        PASS if exists else FAIL,
        {
            "init_weights": args.init_weights,
            "index_exists": Path(args.init_weights + ".index").exists(),
            "checkpoint_prefix_exists": exists,
        },
    )


def check_manifest(args: argparse.Namespace) -> CheckResult:
    if not args.manifest.exists():
        return _result("manifest", FAIL, {"error": "manifest file does not exist", "path": args.manifest})
    df = pd.read_csv(args.manifest)
    required = {
        "cohort",
        "nsrrid",
        "subject_id",
        "split",
        "edf_path",
        "annotation_path",
        "available_channels",
        "primary_channel",
        "ahi",
        "valid_label_epochs",
        "has_required_inputs",
    }
    missing = sorted(required.difference(df.columns))
    usable = df[_bool_mask(df["has_required_inputs"])] if "has_required_inputs" in df else pd.DataFrame()
    leakage = 0
    if "subject_id" in df and "split" in df:
        leakage = int((df.groupby("subject_id")["split"].nunique(dropna=False) > 1).sum())

    sample_rows = usable.sample(
        n=min(args.annotation_sample_count, len(usable)), random_state=args.seed
    ) if not usable.empty else pd.DataFrame()
    parsed = []
    for _, row in sample_rows.iterrows():
        raw = parse_sleep_stages(Path(str(row["annotation_path"])))
        mapped = map_sleep_stages(raw)
        parsed.append(
            {
                "cohort": row["cohort"],
                "nsrrid": str(row["nsrrid"]),
                "raw_epochs": int(raw.size),
                "valid_mapped_epochs": int(np.sum(mapped >= 0)),
            }
        )

    status = PASS if not missing and len(usable) > 0 and leakage == 0 and len(parsed) == len(sample_rows) else FAIL
    return _result(
        "manifest",
        status,
        {
            "path": args.manifest,
            "rows": len(df),
            "usable_rows": len(usable),
            "split_counts": df["split"].value_counts(dropna=False).to_dict() if "split" in df else {},
            "subject_split_leakage_count": leakage,
            "missing_columns": missing,
            "annotation_samples": parsed,
        },
    )


def _validate_cache_arrays(sample: Dict[str, np.ndarray]) -> List[str]:
    errors: List[str] = []
    expected_shapes = {
        "signal_respi": (FULL_NIGHT_SAMPLES, 1),
        "is_data": (EPOCHS_PER_NIGHT, 1),
        "sleep_label": (EPOCHS_PER_NIGHT, N_SLEEP_CLASSES),
        "sleep_label_int": (EPOCHS_PER_NIGHT, 1),
        "AHI": (1, 1),
        "domain_label": (N_DOMAIN_CLASSES,),
    }
    for key, shape in expected_shapes.items():
        if key not in sample:
            errors.append(f"missing {key}")
        elif tuple(sample[key].shape) != shape:
            errors.append(f"{key} shape {sample[key].shape} != {shape}")
    if errors:
        return errors
    if not np.isfinite(sample["signal_respi"]).all():
        errors.append("signal_respi contains NaN/Inf")
    if not np.isfinite(sample["AHI"]).all():
        errors.append("AHI contains NaN/Inf")
    domain = sample["domain_label"].astype(np.float32)
    if not np.isclose(float(domain.sum()), 1.0, atol=1e-4):
        errors.append("domain_label is not one-hot")
    is_data = sample["is_data"].reshape(-1).astype(bool)
    one_hot_sum = sample["sleep_label"].sum(axis=-1)
    if np.any(one_hot_sum[is_data] < 0.999):
        errors.append("valid is_data epochs do not have one-hot sleep labels")
    if np.any(one_hot_sum[~is_data] > 1e-5):
        errors.append("invalid is_data epochs have nonzero sleep labels")
    return errors


def check_cache(args: argparse.Namespace) -> CheckResult:
    if not args.cache_manifest.exists():
        return _result(
            "cache",
            FAIL,
            {"error": "cache manifest file does not exist", "path": args.cache_manifest},
        )
    df = _read_cache_manifest(args.cache_manifest)
    if df.empty:
        return _result("cache", FAIL, {"error": "cache manifest has no usable rows"})

    sample_rows = df.sample(n=min(args.cache_sample_count, len(df)), random_state=args.seed)
    checked = []
    failures = []
    for _, row in sample_rows.iterrows():
        path = Path(str(row["cache_path"]))
        if not path.exists():
            failures.append({"path": str(path), "errors": ["cache file does not exist"]})
            continue
        sample = _load_npz_sample(path)
        errors = _validate_cache_arrays(sample)
        if "annotation_path" in row and Path(str(row["annotation_path"])).exists():
            raw = parse_sleep_stages(Path(str(row["annotation_path"])))
            mapped = map_sleep_stages(raw)
            cached = sample["sleep_label_int"].reshape(-1)
            n = min(len(mapped), len(cached), EPOCHS_PER_NIGHT)
            mismatch = int(np.sum(cached[:n] != mapped[:n]))
            if mismatch:
                errors.append(f"sleep_label_int differs from XML mapping in {mismatch} epochs")
        checked.append(
            {
                "path": path,
                "valid_epochs": int(sample["is_data"].sum()),
                "ahi": float(sample["AHI"].reshape(-1)[0]),
            }
        )
        if errors:
            failures.append({"path": str(path), "errors": errors})
    return _result(
        "cache",
        PASS if not failures else FAIL,
        {
            "path": args.cache_manifest,
            "rows": len(df),
            "split_counts": df["split"].value_counts(dropna=False).to_dict() if "split" in df else {},
            "checked_samples": checked,
            "failures": failures,
        },
    )


def _first_clean_signal_from_cache(args: argparse.Namespace) -> Tuple[np.ndarray, int, str]:
    if args.cache_manifest.exists():
        df = _read_cache_manifest(args.cache_manifest)
        if not df.empty:
            row = df.iloc[0]
            sample = _load_npz_sample(Path(str(row["cache_path"])))
            valid_epochs = int(sample["is_data"].sum())
            return sample["signal_respi"].astype(np.float32), valid_epochs, str(row["cache_path"])
    t = np.arange(FULL_NIGHT_SAMPLES, dtype=np.float32) / np.float32(TARGET_FS)
    clean = np.sin(2.0 * np.pi * 0.25 * t).astype(np.float32).reshape(-1, 1)
    return clean, EPOCHS_PER_NIGHT, "synthetic_15_bpm_sine"


def check_simulator(args: argparse.Namespace) -> CheckResult:
    rng = np.random.default_rng(args.seed)
    clean, valid_epochs, source = _first_clean_signal_from_cache(args)
    views = []
    metadata = []
    for _ in range(args.radar_views):
        radar, meta = simulate_radar_waveform(clean, rng, return_metadata=True)
        views.append(radar)
        metadata.append(meta)
    shape_errors = [tuple(v.shape) for v in views if tuple(v.shape) != tuple(clean.shape)]
    finite = all(np.isfinite(v).all() for v in views)
    diffs = []
    for i in range(1, len(views)):
        diffs.append(float(np.mean(np.abs(views[0] - views[i]))))
    n_eval = max(0, min(valid_epochs * SAMPLES_PER_EPOCH, clean.shape[0]))
    clean_bpm = _dominant_breath_rate_bpm(clean[:n_eval]) if n_eval else float("nan")
    radar_bpms = [_dominant_breath_rate_bpm(v[:n_eval]) if n_eval else float("nan") for v in views]
    bpm_ok = all((not np.isfinite(bpm)) or (4.8 <= bpm <= 42.0) for bpm in radar_bpms)
    varied = (len(diffs) == 0) or any(diff > 1e-3 for diff in diffs)
    status = PASS if not shape_errors and finite and bpm_ok and varied else FAIL
    return _result(
        "radar_simulator",
        status,
        {
            "source": source,
            "input_shape": tuple(clean.shape),
            "output_shapes": [tuple(v.shape) for v in views],
            "all_finite": finite,
            "mean_abs_diff_vs_first_view": diffs,
            "clean_breath_rate_bpm": clean_bpm,
            "radar_breath_rate_bpm": radar_bpms,
            "domain_labels": [m["domain_label"] for m in metadata],
            "uses_1d_demodulated_proxy": all(v.ndim == 2 and v.shape[1] == 1 for v in views),
        },
    )


def _import_tensorflow() -> Tuple[Any, Optional[str]]:
    try:
        import tensorflow as tf  # type: ignore

        return tf, None
    except Exception as exc:
        return None, str(exc)


def check_gpu(args: argparse.Namespace) -> CheckResult:
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        nvidia_ok = proc.returncode == 0
        nvidia_detail = (proc.stdout + proc.stderr).strip()
    except Exception as exc:
        nvidia_ok = False
        nvidia_detail = str(exc)

    tf, tf_error = _import_tensorflow()
    tf_gpus: List[str] = []
    if tf is not None:
        tf_gpus = [str(device) for device in tf.config.list_physical_devices("GPU")]

    if nvidia_ok and (tf is None or tf_gpus or not args.require_tf_gpu):
        status = PASS
    elif args.require_gpu:
        status = FAIL
    else:
        status = SKIP
    return _result(
        "gpu_environment",
        status,
        {
            "nvidia_smi_ok": nvidia_ok,
            "nvidia_smi_output": nvidia_detail[:4000],
            "tensorflow_import_error": tf_error,
            "tensorflow_gpus": tf_gpus,
            "require_gpu": args.require_gpu,
            "require_tf_gpu": args.require_tf_gpu,
        },
    )


def check_tf_data(args: argparse.Namespace) -> CheckResult:
    if args.skip_tf_checks:
        return _result("tf_data", SKIP, {"reason": "--skip-tf-checks was set"})
    tf, tf_error = _import_tensorflow()
    if tf is None:
        return _result("tf_data", SKIP, {"reason": "TensorFlow import failed", "error": tf_error})
    if not args.cache_manifest.exists():
        return _result("tf_data", FAIL, {"error": "cache manifest does not exist"})
    df = _read_cache_manifest(args.cache_manifest)
    if df.empty:
        return _result("tf_data", FAIL, {"error": "cache manifest has no usable rows"})
    split = args.dataset_split
    if "split" in df and split not in set(df["split"].astype(str)):
        split = str(df["split"].iloc[0])

    from .dataset import make_paired_fullnight_dataset, make_ssl_chunk_dataset, make_supervised_dataset

    before_npz = set(str(p) for p in args.cache_manifest.parent.rglob("*.npz"))
    supervised = {}
    for mode in ("belt", "radar", "mixed"):
        ds = make_supervised_dataset(
            args.cache_manifest,
            split=split,
            batch_size=1,
            mode=mode,
            shuffle=False,
            repeat=False,
            seed=args.seed,
        )
        x, sleep_label, is_data, ahi, domain = next(iter(ds.take(1)))
        supervised[mode] = {
            "x_shape": tuple(x.shape),
            "sleep_label_shape": tuple(sleep_label.shape),
            "is_data_shape": tuple(is_data.shape),
            "ahi_shape": tuple(ahi.shape),
            "domain_shape": tuple(domain.shape),
            "x_dtype": x.dtype.name,
            "is_data_dtype": is_data.dtype.name,
        }
    paired_ds = make_paired_fullnight_dataset(
        args.cache_manifest,
        split=split,
        batch_size=1,
        shuffle=False,
        repeat=False,
        seed=args.seed,
    )
    belt, radar, is_data = next(iter(paired_ds.take(1)))
    chunk_ds = make_ssl_chunk_dataset(
        args.cache_manifest,
        split=split,
        batch_size=1,
        chunk_epochs=args.chunk_epochs,
        chunks_per_night=1,
        shuffle=False,
        repeat=False,
        seed=args.seed,
    )
    belt_chunk, radar_chunk = next(iter(chunk_ds.take(1)))
    after_npz = set(str(p) for p in args.cache_manifest.parent.rglob("*.npz"))
    expected_chunk = args.chunk_epochs * SAMPLES_PER_EPOCH
    shape_ok = all(
        details["x_shape"][1:] == (FULL_NIGHT_SAMPLES, 1)
        and details["sleep_label_shape"][1:] == (EPOCHS_PER_NIGHT, N_SLEEP_CLASSES)
        and details["is_data_shape"][1:] == (EPOCHS_PER_NIGHT, 1)
        and details["domain_shape"][1:] == (N_DOMAIN_CLASSES,)
        for details in supervised.values()
    )
    shape_ok = shape_ok and tuple(belt.shape[1:]) == (FULL_NIGHT_SAMPLES, 1)
    shape_ok = shape_ok and tuple(radar.shape[1:]) == (FULL_NIGHT_SAMPLES, 1)
    shape_ok = shape_ok and tuple(is_data.shape[1:]) == (EPOCHS_PER_NIGHT, 1)
    shape_ok = shape_ok and tuple(belt_chunk.shape[1:]) == (expected_chunk, 1)
    shape_ok = shape_ok and tuple(radar_chunk.shape[1:]) == (expected_chunk, 1)
    return _result(
        "tf_data",
        PASS if shape_ok and before_npz == after_npz else FAIL,
        {
            "tensorflow_version": tf.__version__,
            "split": split,
            "supervised_batches": supervised,
            "paired_fullnight_shapes": {
                "belt": tuple(belt.shape),
                "radar": tuple(radar.shape),
                "is_data": tuple(is_data.shape),
            },
            "chunk_shapes": {
                "belt_chunk": tuple(belt_chunk.shape),
                "radar_chunk": tuple(radar_chunk.shape),
            },
            "online_radar_wrote_new_npz": sorted(after_npz - before_npz),
        },
    )


def check_model_contract(args: argparse.Namespace) -> CheckResult:
    if not args.model_forward:
        return _result(
            "model_contract",
            SKIP,
            {"reason": "set --model-forward to run full-night model shape and checkpoint checks"},
        )
    tf, tf_error = _import_tensorflow()
    if tf is None:
        return _result("model_contract", SKIP, {"reason": "TensorFlow import failed", "error": tf_error})
    from model_respi import Sleep_NET

    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    model = Sleep_NET(n_kernel=args.n_kernel)
    dummy = tf.zeros((1, FULL_NIGHT_SAMPLES, 1), dtype=tf.float32)
    sleep_pred, ahi_pred, domain_pred = model(dummy, training=False)
    if args.init_weights:
        model.load_weights(args.init_weights)
    shapes = {
        "input": tuple(dummy.shape),
        "sleep": tuple(sleep_pred.shape),
        "ahi": tuple(ahi_pred.shape),
        "domain": tuple(domain_pred.shape),
    }
    shape_ok = shapes == {
        "input": (1, FULL_NIGHT_SAMPLES, 1),
        "sleep": (1, EPOCHS_PER_NIGHT, N_SLEEP_CLASSES),
        "ahi": (1, 1),
        "domain": (1, N_DOMAIN_CLASSES),
    }
    finite = (
        bool(np.isfinite(sleep_pred.numpy()).all())
        and bool(np.isfinite(ahi_pred.numpy()).all())
        and bool(np.isfinite(domain_pred.numpy()).all())
    )
    return _result(
        "model_contract",
        PASS if shape_ok and finite else FAIL,
        {
            "tensorflow_version": tf.__version__,
            "weights_loaded": bool(args.init_weights),
            "shapes": shapes,
            "outputs_finite": finite,
        },
    )


def check_eval_report(args: argparse.Namespace) -> CheckResult:
    if not args.eval_report.exists():
        return _result("eval_report_schema", SKIP, {"reason": "eval report does not exist", "path": args.eval_report})
    report = json.loads(args.eval_report.read_text(encoding="utf-8"))
    required = {
        "sleep_accuracy",
        "sleep_macro_f1",
        "sleep_kappa",
        "ahi_mae",
        "ahi_rmse",
        "ahi_corr",
        "mean_prediction_probability_std",
        "mean_breath_rate_abs_error_bpm",
        "confusion_matrix",
        "clean_sleep_accuracy",
        "clean_sleep_macro_f1",
        "clean_ahi_mae",
        "clean_ahi_rmse",
    }
    missing = sorted(required.difference(report))
    return _result(
        "eval_report_schema",
        PASS if not missing else FAIL,
        {
            "path": args.eval_report,
            "missing_keys": missing,
            "available_keys": sorted(report.keys()),
        },
    )


def _status_summary(results: Sequence[CheckResult]) -> str:
    if any(r.status == FAIL for r in results):
        return FAIL
    if any(r.status == SKIP for r in results):
        return "pass_with_skips"
    return PASS


def _render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Phase 1 Acceptance Report",
        "",
        f"Overall: `{report['overall_status']}`",
        f"Generated: `{report['generated_at']}`",
        f"Python: `{report['environment']['python']}`",
        f"Platform: `{report['environment']['platform']}`",
        "",
        "| Check | Status | Details |",
        "| --- | --- | --- |",
    ]
    for check in report["checks"]:
        detail = json.dumps(check["details"], ensure_ascii=True, sort_keys=True)
        if len(detail) > 500:
            detail = detail[:497] + "..."
        detail = detail.replace("|", "\\|")
        lines.append(f"| `{check['name']}` | `{check['status']}` | `{detail}` |")
    lines.append("")
    return "\n".join(lines)


def write_reports(args: argparse.Namespace, results: Sequence[CheckResult]) -> Dict[str, Any]:
    report = {
        "overall_status": _status_summary(results),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.replace("\n", " "),
            "python_executable": sys.executable,
            "platform": platform.platform(),
        },
        "checks": [asdict(r) for r in results],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(_render_markdown(report), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 acceptance checks.")
    parser.add_argument("--data-root", default="data", type=Path)
    parser.add_argument("--manifest", default="phase1_cache/manifest.csv", type=Path)
    parser.add_argument("--cache-manifest", default="phase1_cache/cache_manifest.csv", type=Path)
    parser.add_argument("--cache-dir", default="phase1_cache/clean", type=Path)
    parser.add_argument("--output-json", default="phase1_runs/acceptance_report.json", type=Path)
    parser.add_argument("--output-md", default="phase1_runs/acceptance_report.md", type=Path)
    parser.add_argument("--eval-report", default="phase1_runs/eval_report.json", type=Path)
    parser.add_argument("--init-weights", default="pretrained_model/best_model/best_model")
    parser.add_argument("--cohorts", nargs="+", default=["shhs1", "shhs2"])
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--prepare-smoke-data", action="store_true")
    parser.add_argument("--manifest-limit-per-cohort", default=12, type=int)
    parser.add_argument("--nights-per-split", default=1, type=int)
    parser.add_argument("--overwrite-smoke-cache", action="store_true")
    parser.add_argument("--annotation-sample-count", default=3, type=int)
    parser.add_argument("--cache-sample-count", default=3, type=int)
    parser.add_argument("--radar-views", default=3, type=int)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--chunk-epochs", default=16, type=int)
    parser.add_argument("--skip-tf-checks", action="store_true")
    parser.add_argument("--model-forward", action="store_true")
    parser.add_argument("--n-kernel", default=9, type=int)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--require-tf-gpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checks: List[Tuple[str, Callable[[], CheckResult]]] = []
    if args.prepare_smoke_data:
        checks.append(("prepare_smoke_data", lambda: prepare_smoke_data(args)))
    checks.extend(
        [
            ("py_compile", lambda: check_py_compile(args)),
            ("data_layout", lambda: check_data_layout(args)),
            ("checkpoint_files", lambda: check_checkpoint(args)),
            ("manifest", lambda: check_manifest(args)),
            ("cache", lambda: check_cache(args)),
            ("radar_simulator", lambda: check_simulator(args)),
            ("gpu_environment", lambda: check_gpu(args)),
            ("tf_data", lambda: check_tf_data(args)),
            ("model_contract", lambda: check_model_contract(args)),
            ("eval_report_schema", lambda: check_eval_report(args)),
        ]
    )
    results = [_safe_check(name, fn) for name, fn in checks]
    report = write_reports(args, results)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if report["overall_status"] == FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
