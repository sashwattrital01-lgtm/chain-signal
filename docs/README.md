# ChainSignal Documentation

A public-data feasibility study of corridor early warning. Start with the case study, then use the cards and protocol to inspect the evidence.

| Document | What it answers |
|---|---|
| [Case study](case_study.md) | Why this problem, how the system works, what the evidence says |
| [Model card](model_card.md) | What the model is for, how it was trained, where it fails |
| [Data card](data_card.md) | Where the data came from, what was removed, what biases remain |
| [Validation protocol](validation_protocol.md) | Splits, leakage controls, label definition, event replay, economics |
| [Business case](business_case.md) | Who pays, what changes, how a pilot would run |
| [ADR-0001](adr/0001-public-portwatch-benchmark.md) | Why PortWatch, why a stylised corridor, why public data |
| [ADR-0002](adr/0002-label-choice.md) | Why a 20% / 7-day forward label, and what it misses |

## Reading paths

**Recruiter or hiring manager (10 minutes):**

1. [Case study](case_study.md) — executive summary and results.
2. [Business case](business_case.md) — the decision and the pilot.
3. `reports/executive_report.pdf` — five-page memo.

**Technical reviewer (30 minutes):**

1. [Model card](model_card.md) — candidates, calibration, ablations.
2. [Validation protocol](validation_protocol.md) — splits, leakage, event replay.
3. [Data card](data_card.md) — provenance and biases.
4. `reports/model_metrics.csv`, `reports/threshold_frontier.csv`, `reports/event_backtest.csv`.

**Domain reviewer (20 minutes):**

1. [Case study](case_study.md) — corridor and event replay.
2. [Business case](business_case.md) — value levers and pilot design.
3. [Data card](data_card.md) — what the data is not.

## The one-paragraph version

ChainSignal turns public IMF PortWatch port-call and chokepoint-transit data into calibrated node-day stress probabilities on a 31-node China–EU corridor. The champion logistic regression reaches test PR-AUC 0.093 against a 4.01% base rate, detects Shanghai 2022 but misses Suez 2021 and the Red Sea 2023 at event-specific cutoffs, and produces a $992.5K review queue against $671K of protected value from the one detected event. The project is a feasibility study: the pipeline, validation, event replay, and negative economics are the deliverable, not a production warning system.

## Reproduce

```powershell
$env:PYTHONPATH='src'
python scripts/download_data.py --config configs/base.yaml
python scripts/build_features.py --config configs/base.yaml
python scripts/train_model.py --config configs/base.yaml
python scripts/run_backtest.py --config configs/base.yaml
python -m chainsignal.reporting --config configs/base.yaml
python -m pytest -q
python -m ruff check src tests
```

## Documentation conventions

- **Measured** means computed from the committed artefacts.
- **Modelled** means an explicit assumption, not an audited outcome.
- **Illustrative** means a planning number that must be validated in a pilot.
- Every headline number in the README and PDF is reproducible from `reports/`.
- The negative result is part of the evidence, not a footnote.

---

*ChainSignal is the third project in a portfolio for Tsinghua University's IMIS program. The companion flagships are SilkRoad Lens and RiskBridge.*
