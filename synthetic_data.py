"""Generate synthetic nightly CPAP usage records.

Everything here is made up. No real patient data, no real device export
format and no published model parameters are used.

Each synthetic patient follows one of six illustrative usage patterns.
Every night has a "true" number of hours of use, plus the date on which the
device uploaded that night's data. Uploads are usually next-day, but some
arrive late and some never arrive (device offline), which is what makes
real-world device data tricky.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

# Illustrative usage patterns: mean hours of use per night over the first
# 30 nights. These shapes are invented for the demo.
PATTERNS: dict[str, callable] = {
    "consistent high use": lambda n: np.full(n, 7.0),
    "moderate steady use": lambda n: np.full(n, 4.8),
    "gradual decline": lambda n: np.linspace(6.8, 2.5, n),
    "early drop-off": lambda n: np.where(np.arange(n) < 6, 5.0, 0.6),
    "slow starter": lambda n: np.linspace(1.8, 6.5, n),
    "very low use": lambda n: np.full(n, 0.4),
}

N_NIGHTS = 30


@dataclass
class NightRecord:
    patient_id: str
    night: int  # 1 = first night of therapy
    night_date: date
    hours: float  # what the device recorded (0.0 = device on, mask not used)
    uploaded_on: date | None  # None = never uploaded (device offline)


def make_patient(
    patient_id: str,
    pattern: str,
    setup_date: date,
    rng: np.random.Generator,
    late_upload_rate: float = 0.2,
    offline_rate: float = 0.025,
) -> list[NightRecord]:
    """Create 30 nights of synthetic records for one patient."""
    mean_hours = PATTERNS[pattern](N_NIGHTS)
    records = []
    offline_left = 0
    for i in range(N_NIGHTS):
        night_date = setup_date + timedelta(days=i)

        # Nightly use: noisy around the pattern, with some skipped nights.
        hours = rng.normal(mean_hours[i], 1.0)
        if rng.random() < 0.06:
            hours = 0.0
        hours = float(np.clip(hours, 0.0, 10.0))

        # Upload behaviour: next day, late (2-5 days), or offline stretches.
        if offline_left == 0 and rng.random() < offline_rate:
            offline_left = int(rng.integers(2, 6))
        if offline_left > 0:
            uploaded_on = None
            offline_left -= 1
        elif rng.random() < late_upload_rate:
            uploaded_on = night_date + timedelta(days=int(rng.integers(2, 6)))
        else:
            uploaded_on = night_date + timedelta(days=1)

        records.append(NightRecord(patient_id, i + 1, night_date, round(hours, 2), uploaded_on))
    return records


def make_cohort(n_per_pattern: int = 50, seed: int = 7) -> tuple[list[NightRecord], dict[str, str]]:
    """Create a cohort with an equal number of patients per pattern.

    Returns the night records and the true pattern for each patient.
    """
    rng = np.random.default_rng(seed)
    records: list[NightRecord] = []
    truth: dict[str, str] = {}
    start = date(2027, 1, 4)
    k = 0
    for pattern in PATTERNS:
        for _ in range(n_per_pattern):
            pid = f"P{k:04d}"
            setup = start + timedelta(days=int(rng.integers(0, 60)))
            records.extend(make_patient(pid, pattern, setup, rng))
            truth[pid] = pattern
            k += 1
    return records, truth
