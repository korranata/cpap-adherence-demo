# CPAP adherence demo: missing data is not non-use

A small, runnable demo on **synthetic data** of two ideas from my work on a CPAP adherence trial:

1. **Label each night by what you actually know about it**: used, not used, awaiting upload, or no sync.
2. **Assign patients to usage patterns early in therapy** (mean hours over nights 1–3, 1–7 and 1–14) with a nearest-centroid rule, using only the nights whose data has arrived.

![Six illustrative usage patterns, and one synthetic patient's first 14 nights coloured by data status](example.png)

## Why this matters

CPAP machines upload each night's data to the manufacturer's cloud, but uploads are often late, and sometimes a device is offline for days. If a pipeline treats "no data yet" as "0 hours", good users start to look like non-users. In an adherence study, non-use is itself one of the patterns you are trying to detect, so this error goes straight into the results.

When I built the data pipeline for an MRC-funded CPAP trial at Imperial College London in 2026, checking the pipeline's output against the source data showed exactly this problem. I changed it so that non-use is confirmed rather than assumed.

That pipeline, its code and its data stay private. **Everything in this repository is new code written for this demo, on made-up data.** The six usage patterns and their centroids are illustrative; they are not the published model used in the trial.

## Run it

```bash
pip install -r requirements.txt
python demo.py
python -m pytest
```

## Result (300 synthetic patients, seed 7)

Status of nights 1–14 on the morning after night 14:

| Status | Nights | Share |
| --- | ---: | ---: |
| USED | 3,192 | 76% |
| NOT_USED | 570 | 14% |
| AWAITING_UPLOAD | 194 | 5% |
| NO_SYNC | 244 | 6% |

Classifying on the morning after night 14:

| Method | Patients assessed | Accuracy | Good users wrongly put in a low-use pattern | Pending |
| --- | ---: | ---: | ---: | ---: |
| Naive (missing night = 0 hours) | 300 | 75% | 13 | 0 |
| Status-aware | 263 | 86% | 1 | 37 |

Counting missing nights as zero put 13 of the 200 patients who were using CPAP reasonably well into a low-use pattern. Using only the nights that had arrived cut that to 1 and raised accuracy among assessed patients from 75% to 86%.

The trade-off is that 37 patients (12%) are reported as **pending**, because too few of their nights had arrived. On that morning, that is the honest answer. Most of them stay pending three days later because their device is offline, which is a prompt to contact the patient, not a behaviour label.

## Files

| File | What it does |
| --- | --- |
| `synthetic_data.py` | Six illustrative usage patterns; noisy nightly use; late uploads and offline stretches |
| `data_status.py` | Labels each night USED, NOT_USED, AWAITING_UPLOAD or NO_SYNC as of a run date |
| `classify.py` | Window means and nearest-centroid assignment, naive versus status-aware |
| `demo.py` | Runs the comparison, prints the tables and saves `example.png` |
| `test_demo.py` | Unit tests for the status rules and the classifier |

## Limitations

- The data are synthetic. Real usage and upload delays are messier.
- Accuracy here only measures how well the rule recovers the pattern each synthetic patient was generated from. It says nothing about real patients.
- A real system also has to handle device and mask changes, time zones, and the clinical context behind each night.

## About

Korranat Amornrattanaroj (Ju), clinical sleep physiologist and health data scientist. The code was written with an AI coding assistant (Claude), based on the approach I designed for the trial pipeline.

MIT licence.
