"""Shared constants for the Phase 1 mmWave adaptation pipeline."""

from __future__ import annotations

from typing import Dict, Tuple


SECONDS_PER_EPOCH = 30
EPOCHS_PER_NIGHT = 1200
SAMPLES_PER_EPOCH = 1024
TARGET_FS = SAMPLES_PER_EPOCH / SECONDS_PER_EPOCH
FULL_NIGHT_SAMPLES = EPOCHS_PER_NIGHT * SAMPLES_PER_EPOCH
FULL_NIGHT_SECONDS = EPOCHS_PER_NIGHT * SECONDS_PER_EPOCH

N_SLEEP_CLASSES = 4
SLEEP_STAGE_NAMES: Tuple[str, ...] = ("Wake", "Light", "Deep", "REM")
UNKNOWN_STAGE = -1

# SHHS/NSRR sleep-stage convention:
# 0 Wake, 1 N1, 2 N2, 3 N3, 4 N4, 5 REM.
SHHS_TO_RESSLEEPNET_STAGE: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 3,
}

RESPIRATORY_CHANNEL_PRIORITY: Tuple[str, ...] = (
    "THOR RES",
    "ABDO RES",
    "AIRFLOW",
    "New Air",
)

# Prefer AHI definitions closest to common AASM 3%/4% hypopnea thresholds, then
# fall back to RDI columns available in SHHS releases.
AHI_COLUMN_PRIORITY: Tuple[str, ...] = (
    "ahi_a0h3",
    "ahi_a0h4",
    "rdi3p",
    "rdi4p",
    "slp_rdi",
    "oahi",
    "rdi0p",
)

DOMAIN_NAMES: Tuple[str, ...] = (
    "belt_clean",
    "radar_60_clean",
    "radar_60_noisy",
    "radar_77_clean",
    "radar_77_noisy",
)
N_DOMAIN_CLASSES = len(DOMAIN_NAMES)

