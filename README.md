# Airline Financial Graph Learning

This repository contains the original airline transaction preprocessing and integrity audit, and a separate reproducibility package for an invoice-period review experiment. The review experiment uses the anonymized BPI Challenge 2019 procurement event log.

## Review workloads and forecast retention

The [Annals reproducibility directory](annals/) contains the code for Propositions 1–7, the algorithm implementations and synthetic checks. Start with the [two-price algorithm](annals/benchmark/retention/frontier.py) or [reproduction guide](annals/README.md).

## Run the review demo

From the repository root, start a local web server.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open [the local demo](http://127.0.0.1:8000) and enter a test code such as `DEMO`. The Vietnamese interface presents candidate months and lets you confirm the suggested month, select a different month, or leave the case unresolved. You can preview a single session or three sessions, then download or copy the local CSV log. The default cases and scores are simulated. The site runs in the browser without an account or backend.

The review queues rank cases by the fine-tuned model score, low baseline confidence, or the product of absolute amount and baseline uncertainty. Every queue uses the boosted pair baseline's proposed month so the web demo can vary which cases are reviewed while holding the proposal fixed. Unresolved cases keep the original proposed month in the demo's error calculation.

## Reproduce the BPI 2019 experiment

Use Python 3.12. Download the official BPI Challenge 2019 CSV ZIP and place it at `artifacts/BPIChallenge2019CSV.zip`. The replay also accepts the extracted CSV. [Dataset and terms of use](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1) · [Official CSV ZIP](https://icpmconference.org/wp-content/uploads/BPIChallenge2019CSV.zip)

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.bpi_close_replay \
  --data artifacts/BPIChallenge2019CSV.zip \
  --out artifacts/bpi_close_replay.csv \
  --export-web artifacts/bpi-web
```

The optional `--export-web` argument creates a second local demo with 72 held-out BPI cases and precomputed model scores. Serve it with `python -m http.server 8000 --bind 127.0.0.1 --directory artifacts/bpi-web`. The replay CSV contains aggregate metrics. The downloaded ZIP, generated demo cases, and exported review logs can be kept locally under `artifacts/`, which Git ignores.

### Method

- **Candidate generation.** Within company and vendor, pair receipts with creation events of the same signed amount at most 90 days apart. Include the receipt month as a fallback. Derive reference labels from purchase order items that have exactly one creation event and one receipt event. Assign vendors to a fixed hash-based holdout.
- **Neural scorer.** Aggregate the candidate evidence by month. Pretrain a 32-unit scorer on a binary candidate objective and fine-tune the same weights on a masked listwise objective with a review option. Use the top month score to rank cases for automation.
- **Baseline and controls.** Fit a histogram gradient-boosted pair classifier with a fixed seed and sum its candidate scores by month. Replay decisions at fixed automatic case coverage and compare independent rankings, shared rosters, and rankings with equal case quotas in 100 amount groups.
- **Metric.** Assume perfect review of all non-automated cases. Move each incorrectly assigned amount from its reference month to the predicted month. Sum absolute net errors across company-month buckets and divide by total absolute receipt value. The CSV reports this value in parts per million, plus gross wrong-month value and automated value share.

### Benchmark result

The split contains 155,904 training receipts and 44,012 held-out receipts. At 50% automatic case coverage, each policy sends 22,006 cases to simulated review.

| Automated roster | Fine-tuned scorer error | Boosted pair baseline error |
| --- | ---: | ---: |
| Each model's own ranking | 0.5270% | 2.2682% |
| Equal quotas by amount | 1.7183% | 3.7005% |
| Same roster selected by the fine-tuned scorer | 0.5270% | 0.5270% |

The independent rankings automate 54.45% of receipt value for the fine-tuned model and 56.22% for the baseline. The equal error on the shared roster makes case routing the main observed advantage at this coverage. The replay uses invoice-creation month and anonymized amounts as proxies, can use candidates on either side of the receipt date, and assumes error-free manual correction. Its conclusions are limited to retrospective procurement-log replay. The browser demo illustrates the workflow. Human review effectiveness falls outside this evaluation.

## Source layout

- `experiments/` contains the BPI reader, model training, boosted baseline, budget-matched replay, and local fixture exporter.
- `web/` contains the standalone review interface and its simulated fixtures.
- `notebooks/`, `scripts/`, and `results/file01_audit/` contain the original airline preprocessing and integrity audit.
