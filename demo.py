"""Run the whole demo on a synthetic cohort and print the comparison.

    python demo.py

Classifies every patient on the morning after night 14, first naively
(missing nights = 0 hours) and then status-aware (missing nights are
excluded, and patients with too little data are reported as pending).
It then re-runs three days later, when late uploads have arrived.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from classify import PENDING, WINDOWS, assign_pattern, features, pattern_centroids
from data_status import AWAITING_UPLOAD, NO_SYNC, NOT_USED, USED, night_status
from synthetic_data import N_NIGHTS, PATTERNS, make_cohort

LOW_USE = {"very low use", "early drop-off"}


def evaluate(by_patient, truth, centroids, days_after_n14: int, status_aware: bool) -> dict:
    correct = pending = wrongly_low = assessed = 0
    for pid, recs in by_patient.items():
        setup = min(r.night_date for r in recs)
        run_date = setup + timedelta(days=WINDOWS[-1] + days_after_n14)
        label = assign_pattern(features(recs, run_date, status_aware), centroids)
        if label == PENDING:
            pending += 1
            continue
        assessed += 1
        correct += label == truth[pid]
        wrongly_low += label in LOW_USE and truth[pid] not in LOW_USE
    return {
        "assessed": assessed,
        "accuracy": correct / assessed if assessed else float("nan"),
        "wrongly_low_use": wrongly_low,
        "pending": pending,
    }


def status_counts(by_patient, days_after_n14: int) -> Counter:
    counts = Counter()
    for recs in by_patient.values():
        setup = min(r.night_date for r in recs)
        run_date = setup + timedelta(days=WINDOWS[-1] + days_after_n14)
        for r in recs[: WINDOWS[-1]]:
            counts[night_status(r, run_date)] += 1
    return counts


def plot_example(by_patient, truth, path="example.png"):
    """Plot the six patterns and one patient's first 14 nights by status."""
    pid = next(p for p, t in truth.items() if t == "consistent high use"
               and any(r.uploaded_on is None for r in by_patient[p][:14]))
    recs = sorted(by_patient[pid], key=lambda r: r.night)[:14]
    run_date = recs[0].night_date + timedelta(days=14)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, curve in PATTERNS.items():
        ax1.plot(range(1, N_NIGHTS + 1), curve(N_NIGHTS), label=name)
    ax1.set(title="Six illustrative usage patterns", xlabel="Night of therapy", ylabel="Mean hours of use")
    ax1.legend(fontsize=7)

    colours = {USED: "tab:blue", NOT_USED: "tab:red", AWAITING_UPLOAD: "tab:orange", NO_SYNC: "tab:grey"}
    for r in recs:
        s = night_status(r, run_date)
        height = r.hours if s == USED else 0.3
        ax2.bar(r.night, height, color=colours[s], label=s)
    handles, labels = ax2.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax2.legend(unique.values(), unique.keys(), fontsize=7)
    ax2.set(title=f"One synthetic patient on the morning after night 14 ({truth[pid]})",
            xlabel="Night of therapy", ylabel="Hours of use (short bars = 0 h or no data)")
    ax2.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    records, truth = make_cohort()
    by_patient = defaultdict(list)
    for r in records:
        by_patient[r.patient_id].append(r)
    centroids = pattern_centroids()

    print(f"Synthetic cohort: {len(by_patient)} patients, {len(PATTERNS)} patterns\n")
    counts = status_counts(by_patient, 0)
    total = sum(counts.values())
    print("Status of nights 1-14 on the morning after night 14:")
    for s in (USED, NOT_USED, AWAITING_UPLOAD, NO_SYNC):
        print(f"  {s:<16} {counts[s]:>5}  ({counts[s] / total:.0%})")

    print("\n                         assessed  accuracy  wrongly 'low use'  pending")
    for days, when in ((0, "morning after N14"), (3, "three days later")):
        for aware in (False, True):
            m = evaluate(by_patient, truth, centroids, days, aware)
            name = f"{'status-aware' if aware else 'naive'}, {when}"
            print(f"{name:<36}{m['assessed']:>4}  {m['accuracy']:>8.0%}  {m['wrongly_low_use']:>17}  {m['pending']:>7}")

    plot_example(by_patient, truth)
    print("\nSaved example.png")


if __name__ == "__main__":
    main()
