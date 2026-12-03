from datetime import date

import numpy as np

from classify import PENDING, assign_pattern, features, pattern_centroids
from data_status import AWAITING_UPLOAD, NO_SYNC, NOT_USED, USED, night_status
from synthetic_data import NightRecord

RUN = date(2027, 2, 1)


def rec(night, night_date, hours, uploaded_on):
    return NightRecord("T1", night, night_date, hours, uploaded_on)


def test_arrived_night_with_use_is_used():
    assert night_status(rec(1, date(2027, 1, 30), 6.5, date(2027, 1, 31)), RUN) == USED


def test_arrived_night_with_zero_hours_is_not_used():
    assert night_status(rec(1, date(2027, 1, 30), 0.0, date(2027, 1, 31)), RUN) == NOT_USED


def test_recent_missing_night_is_awaiting_not_non_use():
    assert night_status(rec(1, date(2027, 1, 30), 6.5, date(2027, 2, 3)), RUN) == AWAITING_UPLOAD


def test_old_missing_night_is_no_sync():
    assert night_status(rec(1, date(2027, 1, 20), 6.5, None), RUN) == NO_SYNC


def test_upload_after_run_date_does_not_count_yet():
    assert night_status(rec(1, date(2027, 1, 31), 7.0, date(2027, 2, 2)), RUN) == AWAITING_UPLOAD


def test_status_aware_ignores_missing_nights_but_naive_counts_them_as_zero():
    start = date(2027, 1, 1)
    recs = [rec(i + 1, date(2027, 1, 1 + i), 7.0, date(2027, 1, 2 + i)) for i in range(14)]
    recs[1] = rec(2, date(2027, 1, 2), 7.0, None)  # one night never uploaded
    run = date(2027, 1, 15)
    aware = features(recs, run, status_aware=True)
    naive = features(recs, run, status_aware=False)
    assert np.allclose(aware, 7.0)
    assert naive[0] < 7.0


def test_too_little_data_is_pending():
    recs = [rec(i + 1, date(2027, 1, 1 + i), 7.0, None) for i in range(14)]
    assert assign_pattern(features(recs, date(2027, 1, 15), status_aware=True), pattern_centroids()) == PENDING


def test_nearest_centroid_picks_high_use():
    c = pattern_centroids()
    assert assign_pattern(np.array([7.1, 6.9, 7.0]), c) == "consistent high use"
