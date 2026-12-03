"""Label each night by what we actually know about it on a given run date.

The point: a night with no data is not the same as a night without CPAP use.

    USED             data arrived, hours > 0
    NOT_USED         data arrived, hours == 0 (device on, therapy not used)
    AWAITING_UPLOAD  no data yet, but the night is recent (upload may be late)
    NO_SYNC          no data after the grace period (device likely offline)

Only USED and NOT_USED are real evidence about behaviour. Treating
AWAITING_UPLOAD or NO_SYNC nights as zero hours makes good users look
like non-users.
"""

from __future__ import annotations

from datetime import date

from synthetic_data import NightRecord

USED = "USED"
NOT_USED = "NOT_USED"
AWAITING_UPLOAD = "AWAITING_UPLOAD"
NO_SYNC = "NO_SYNC"

GRACE_DAYS = 3


def night_status(record: NightRecord, run_date: date, grace_days: int = GRACE_DAYS) -> str:
    """Status of one night as seen on run_date."""
    arrived = record.uploaded_on is not None and record.uploaded_on <= run_date
    if arrived:
        return USED if record.hours > 0 else NOT_USED
    days_since_night = (run_date - record.night_date).days
    return AWAITING_UPLOAD if days_since_night <= grace_days else NO_SYNC


def observed_hours(record: NightRecord, run_date: date) -> float | None:
    """Hours of use if the night has arrived by run_date, else None."""
    status = night_status(record, run_date)
    return record.hours if status in (USED, NOT_USED) else None
