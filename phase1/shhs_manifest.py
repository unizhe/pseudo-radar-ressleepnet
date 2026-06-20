"""Build an SHHS night manifest for Phase 1 preprocessing."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .constants import (
    AHI_COLUMN_PRIORITY,
    RESPIRATORY_CHANNEL_PRIORITY,
    SHHS_TO_RESSLEEPNET_STAGE,
    UNKNOWN_STAGE,
)


def _import_pyedflib():
    try:
        import pyedflib  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pyedflib is required to inspect SHHS EDF files. Install it with "
            "`pip install pyedflib` in the ResSleepNet environment."
        ) from exc
    return pyedflib


def parse_nsrrid(path: Path) -> Optional[str]:
    match = re.search(r"shhs[12]-(\d+)", path.name)
    return match.group(1) if match else None


def parse_cohort(path: Path) -> Optional[str]:
    match = re.search(r"(shhs[12])", str(path))
    return match.group(1) if match else None


def load_ahi_tables(data_root: Path) -> Dict[Tuple[str, str], float]:
    """Load AHI/RDI values keyed by `(cohort, nsrrid)`."""

    candidates = {
        "shhs1": data_root / "datasets" / "shhs1-dataset-0.13.0.csv",
        "shhs2": data_root / "datasets" / "shhs2-dataset-0.13.0-utf8.csv",
    }
    ahi: Dict[Tuple[str, str], float] = {}
    for cohort, csv_path in candidates.items():
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, low_memory=False)
        if "nsrrid" not in df.columns:
            continue
        lower_to_col = {c.lower(): c for c in df.columns}
        columns = [lower_to_col[c.lower()] for c in AHI_COLUMN_PRIORITY if c.lower() in lower_to_col]
        if not columns:
            continue
        for _, row in df.iterrows():
            nsrrid = str(int(row["nsrrid"])) if not pd.isna(row["nsrrid"]) else ""
            value = np.nan
            for col in columns:
                candidate = row[col]
                if not pd.isna(candidate):
                    value = float(candidate)
                    break
            if nsrrid and np.isfinite(value):
                ahi[(cohort, nsrrid)] = float(value)
    return ahi


def annotation_has_sleep_stages(path: Path) -> bool:
    """Cheaply check whether an XML file contains staged hypnogram entries."""

    needle = b"SleepStage"
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                return False
            if needle in chunk:
                return True


def find_annotation_file(data_root: Path, cohort: str, nsrrid: str) -> Tuple[Optional[Path], str]:
    """Prefer an XML that contains sleep stages.

    Some NSRR event files contain respiratory events but no `<SleepStage>`
    entries, while the corresponding Profusion XML still carries the staged
    hypnogram. The manifest therefore checks stage availability before choosing
    the annotation source.
    """

    candidates = (
        (
            data_root
            / "polysomnography"
            / "annotations-events-nsrr"
            / cohort
            / f"{cohort}-{nsrrid}-nsrr.xml",
            "nsrr",
        ),
        (
            data_root
            / "polysomnography"
            / "annotations-events-profusion"
            / cohort
            / f"{cohort}-{nsrrid}-profusion.xml",
            "profusion",
        ),
    )
    for path, source in candidates:
        if path.exists() and annotation_has_sleep_stages(path):
            return path, source
    for path, source in candidates:
        if path.exists():
            return path, source
    return None, "missing"


def parse_sleep_stages(annotation_path: Path) -> np.ndarray:
    """Parse raw SHHS sleep-stage integers from XML annotations."""

    root = ET.parse(annotation_path).getroot()
    values: List[int] = []
    for elem in root.findall(".//SleepStage"):
        if elem.text is None:
            continue
        try:
            values.append(int(float(elem.text.strip())))
        except ValueError:
            values.append(UNKNOWN_STAGE)
    return np.asarray(values, dtype=np.int16)


def map_sleep_stages(raw_stages: Sequence[int]) -> np.ndarray:
    mapped = np.full(len(raw_stages), UNKNOWN_STAGE, dtype=np.int16)
    for i, value in enumerate(raw_stages):
        mapped[i] = SHHS_TO_RESSLEEPNET_STAGE.get(int(value), UNKNOWN_STAGE)
    return mapped


def inspect_edf(edf_path: Path) -> Dict[str, object]:
    """Return channel availability, sampling rates, and duration."""

    pyedflib = _import_pyedflib()
    reader = pyedflib.EdfReader(str(edf_path))
    try:
        labels = [str(label) for label in reader.getSignalLabels()]
        sample_rates = [float(reader.getSampleFrequency(i)) for i in range(reader.signals_in_file)]
        available = [ch for ch in RESPIRATORY_CHANNEL_PRIORITY if ch in labels]
        primary = available[0] if available else ""
        duration = float(reader.file_duration)
    finally:
        reader.close()
    return {
        "channel_names": "|".join(labels),
        "channel_sfreqs": "|".join(str(x) for x in sample_rates),
        "available_channels": "|".join(available),
        "primary_channel": primary,
        "duration_sec": duration,
    }


def deterministic_subject_split(
    subject_ids: Iterable[str],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> Dict[str, str]:
    ids = np.asarray(sorted(set(subject_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_train = int(round(len(ids) * train_frac))
    n_val = int(round(len(ids) * val_frac))
    split: Dict[str, str] = {}
    for sid in ids[:n_train]:
        split[str(sid)] = "train"
    for sid in ids[n_train : n_train + n_val]:
        split[str(sid)] = "val"
    for sid in ids[n_train + n_val :]:
        split[str(sid)] = "test"
    return split


def build_manifest(
    data_root: Path,
    cohorts: Sequence[str] = ("shhs1", "shhs2"),
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    data_root = Path(data_root)
    ahi = load_ahi_tables(data_root)
    rows: List[Dict[str, object]] = []

    for cohort in cohorts:
        edf_dir = data_root / "polysomnography" / "edfs" / cohort
        edf_files = sorted(edf_dir.glob(f"{cohort}-*.edf"))
        if limit is not None:
            edf_files = edf_files[:limit]
        for edf_path in edf_files:
            nsrrid = parse_nsrrid(edf_path)
            if not nsrrid:
                continue
            annotation_path, annotation_source = find_annotation_file(data_root, cohort, nsrrid)
            row: Dict[str, object] = {
                "cohort": cohort,
                "nsrrid": nsrrid,
                "subject_id": nsrrid,
                "edf_path": str(edf_path),
                "annotation_path": str(annotation_path) if annotation_path else "",
                "annotation_source": annotation_source,
                "ahi": ahi.get((cohort, nsrrid), np.nan),
            }
            try:
                row.update(inspect_edf(edf_path))
            except Exception as exc:
                row.update(
                    {
                        "channel_names": "",
                        "channel_sfreqs": "",
                        "available_channels": "",
                        "primary_channel": "",
                        "duration_sec": np.nan,
                        "edf_error": str(exc),
                    }
                )
            if annotation_path:
                try:
                    raw = parse_sleep_stages(annotation_path)
                    mapped = map_sleep_stages(raw)
                    row["num_scored_epochs"] = int(raw.size)
                    row["valid_label_epochs"] = int(np.sum(mapped >= 0))
                except Exception as exc:
                    row["num_scored_epochs"] = 0
                    row["valid_label_epochs"] = 0
                    row["annotation_error"] = str(exc)
            else:
                row["num_scored_epochs"] = 0
                row["valid_label_epochs"] = 0
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    split = deterministic_subject_split(df["subject_id"], train_frac, val_frac, seed)
    df["split"] = df["subject_id"].map(split)
    df["has_required_inputs"] = (
        df["edf_path"].astype(bool)
        & df["annotation_path"].astype(bool)
        & df["available_channels"].astype(bool)
        & df["ahi"].notna()
        & (df["valid_label_epochs"] > 0)
    )
    return df.sort_values(["cohort", "nsrrid"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SHHS Phase 1 manifest.")
    parser.add_argument("--data-root", default="data", type=Path)
    parser.add_argument("--output", default="phase1_cache/manifest.csv", type=Path)
    parser.add_argument("--cohorts", nargs="+", default=["shhs1", "shhs2"])
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--limit", default=None, type=int)
    args = parser.parse_args()

    df = build_manifest(
        data_root=args.data_root,
        cohorts=args.cohorts,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"wrote {len(df)} rows to {args.output}")
    if not df.empty:
        print(df["split"].value_counts(dropna=False).to_string())
        print("usable:", int(df["has_required_inputs"].sum()))


if __name__ == "__main__":
    main()
