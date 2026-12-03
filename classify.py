"""Assign each patient to the nearest usage pattern, early in therapy.

Features are the mean nightly hours over nights 1-3, 1-7 and 1-14. Each
pattern has a centroid (its expected feature values). A patient is assigned
to the pattern whose centroid is closest (Euclidean distance).

Two ways of building the features are compared:

    naive         missing nights count as 0 hours
    status-aware  only nights whose data has arrived are used; if too few
                  nights have arrived, the patient is reported as "pending"
                  instead of being forced into a pattern
"""

from __future__ import annotations

from datetime import date

import numpy as np

from data_status import observed_hours
from synthetic_data import N_NIGHTS, PATTERNS, NightRecord

WINDOWS = (3, 7, 14)
MIN_OBSERVED_FRACTION = 0.6  # need data for at least 60% of nights in a window
PENDING = "pending (not enough data yet)"


def pattern_centroids() -> dict[str, np.ndarray]:
    """Expected feature values for each illustrative pattern."""
    centroids = {}
    for name, curve in PATTERNS.items():
        hours = curve(N_NIGHTS)
        centroids[name] = np.array([hours[:w].mean() for w in WINDOWS])
    return centroids


def features(records: list[NightRecord], run_date: date, status_aware: bool) -> np.ndarray | None:
    """Mean hours over each window, as seen on run_date."""
    records = sorted(records, key=lambda r: r.night)
    values = []
    for w in WINDOWS:
        window = [observed_hours(r, run_date) for r in records[:w]]
        if status_aware:
            seen = [h for h in window if h is not None]
            if len(seen) < MIN_OBSERVED_FRACTION * w:
                return None
            values.append(float(np.mean(seen)))
        else:
            values.append(float(np.mean([h if h is not None else 0.0 for h in window])))
    return np.array(values)


def assign_pattern(feature_vector: np.ndarray | None, centroids: dict[str, np.ndarray]) -> str:
    """Nearest-centroid assignment."""
    if feature_vector is None:
        return PENDING
    distances = {name: float(np.linalg.norm(feature_vector - c)) for name, c in centroids.items()}
    return min(distances, key=distances.get)
