<div align="center">

# ChainSignal

### Public-data corridor early warning → calibrated stress scores → review economics

**A reproducible feasibility study on 89,621 node-days across a 31-node China–EU container corridor.**

[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-0F766E)](.github/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.1.0-0F766E.svg)](CHANGELOG.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0F766E.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/model-logistic%20%2B%20isotonic-0F766E.svg)](docs/model_card.md)
[![Streamlit](https://img.shields.io/badge/app-Streamlit-0F766E.svg)](src/chainsignal/app.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F766E.svg)](LICENSE)

[Case study](docs/case_study.md) · [Executive report](reports/executive_report.pdf) · [Business case](docs/business_case.md) · [Model card](docs/model_card.md)

</div>

> Most corridor dashboards stop at a heat map. This one stops at a calibrated probability, a review queue, a dollar of review cost, and the result that argues against its own model: public port-call data is a weak standalone early-warning signal.

![ChainSignal corridor overview with dated scores, status map, and alert ranking](docs/assets/dashboard.png)

*The Streamlit cockpit, rendered from committed pipeline artifacts. Every number is reproducible.*

## At a glance

| Dimension | ChainSignal | Context |
|---|---:|---|
| Corridor | **31 nodes** | 21 ports, 10 chokepoints |
| PortWatch panel | **89,548 node-days** | 2019-01-01 to 2026-11-29 |
| Modelled node-days | **81,881** | Labelled after eligibility rules |
| Out-of-time test | **29,848 node-days** | 2024-01 to 2026-11, never used for fitting |
| Test prevalence | **4.01%** | 1,197 positive node-days |
| Champion | **Logistic regression** | 61 features, isotonic calibration |
| Test PR-AUC | **0.093** | vs 4.01% base rate |
| Test ROC-AUC | **0.727** | A weak ranker, not a strong classifier |
| Calibration error (ECE) | **1.79%** | Decile calibration, test |
| Operating cutoff | **0.1198** | Max-F1 on 2023 H2 |
| Test recall / precision | **36.0% / 11.2%** | At the operating cutoff |
| Alert-days | **3,843** | Collapse into 397 review episodes |
| Episode precision | **21.9%** | Hit episodes / all episodes |
| Review cost | **$992.5K** | 397 × $2,500 |
| Event replay | **1 of 3** | Shanghai 2022 detected; Suez 2021 and Red Sea 2023 missed |
| Program net | **−$321K** | Event value minus all test review |

**Scope:** 31 nodes · 89,621 feature rows · 61 features · 6 model candidates · 3 event replays · 7 cockpit views. The dollar figures are **illustrative**.

The headline is not the heat map. It is the decision: **which node is under stress, how early, and is a $2,500 review worth it?** The repository makes every step from a public API to a review queue inspectable — including the steps that did not work.

---

## The problem

A China–EU container booking crosses a sequence of ports and chokepoints. An operations team sees its own bookings, not the whole corridor. A blockage at Suez, a lockdown at Shanghai, or a Red Sea diversion changes transit time and cost before it shows up in quarterly financials.

The useful question is not “will freight fall?” It is:

- **Which node is under stress?** A port call is a physical event, not a sentiment score.
- **How early do we know?** A late alert is a post-mortem, not a decision.
- **Is the review worth it?** Every alert consumes analyst time; a queue that fires everywhere is not a signal.
- **What does the evidence actually support?** A weak ranker can still be useful as a watchlist; it cannot be sold as a standalone warning system.

ChainSignal answers those questions with four layers:

1. **Ingest** daily port calls, chokepoint transits, public attention, and hazard events.
2. **Engineer** activity, calendar, graph-propagation, event, and attention features.
3. **Calibrate** a node-day stress probability and choose an operating cutoff on a held-out policy window.
4. **Triage** consecutive alert-days into review episodes and price them against an explicit protected-value model.

The repository reports the full evidence, including the uncomfortable parts: a 0.093 test PR-AUC, two missed events, and a negative program net at the selected cutoff.

---

## What the system does

```text
IMF PortWatch daily ports / chokepoints ─┐
Wikimedia pageviews (attention proxy) ───┼──> node-day panel (31 × 2,891 days)
PortWatch hazard events ─────────────────┘
        ↓
activity + calendar + event + graph + attention features (61)
        ↓
train 2019–2022 · calibrate 2023 H1 · select cutoff 2023 H2
        ↓
calibrated P(next 7-day mean ≤ 80% of trailing 28-day median)
        ↓
alert-days → 7-day-gap episodes → review queue
        ↓
event replay (Suez 2021, Shanghai 2022, Red Sea 2023)
        ↓
review-cost frontier · protected-value model · Streamlit cockpit · executive PDF
```

**Design choices**

- **Physical activity, not news sentiment.** PortWatch counts vessel calls and transits. It is a proxy for disruption, not a TEU forecast.
- **A forward label, not a same-day anomaly.** A node-day is positive when the *next* seven days average at least 20% below the trailing 28-day median, with a minimum activity level.
- **Temporal splits, never a random split.** Train 2019–2022, calibrate 2023 H1, select the cutoff on 2023 H2, test 2024–2026.
- **A separate event replay.** Each event gets a model refit on data ending 30 days before the shock, so no forward label can reach it.
- **Explicit economics.** $2,500 per review episode; $500M annual freight exposure; 10% reroutable; 35% loss rate; at most 14 protected days. These are assumptions, not measured savings.
- **A read-only cockpit.** The app consumes committed artifacts; it does not retrain in the browser.

---

## The data

| Source | Coverage | Use | Notes |
|---|---|---|---|
| [IMF PortWatch](https://portwatch.imf.org/) daily ports | 21 ports, 89,548 node-days | Container port calls | ArcGIS REST; 2019-01-01 to 2026-11-29 |
| IMF PortWatch daily chokepoints | 10 chokepoints | Container transits | Suez, Bab el-Mandeb, Malacca, Hormuz, Cape, Gibraltar, Dover, Taiwan, Korea, Luzon |
| [Wikimedia Pageviews API](https://wikimedia.org/api/rest_v1/) | 88,150 rows, 31 articles | Public-attention proxy | Antwerp article starts 2022-07-11; Bab el-Mandeb has 184 missing days |
| IMF PortWatch disruptions | 132 natural-hazard events | Active-event features | `active_events`, `events_last_7d`, `max_alert_rank` |
| IMF PortWatch port metadata | 2,071 ports | Reference table | Used for provenance, not modelling |

The raw files are not redistributed; `data/raw/manifest.json` records row counts, sizes, and SHA-256 checksums. The processed node-day panel and report artifacts are committed so the app and PDF work immediately.

**What the data is not:** TEU, bookings, carrier schedules, inventory, or live shipment data. PortWatch is a public physical-activity proxy. A real deployment needs booking-level outcomes, AIS, port queues, and carrier schedules.

**GDELT was evaluated but not used.** The DOC API returned persistent HTTP 429 from the build environment. Wikimedia pageviews provide a reproducible, key-free attention series; they are a salience proxy, not a demand signal.

See the [data card](docs/data_card.md) for provenance, cleaning, coverage, and biases.

---

## The label and the split

A node-day is **positive** when:

```text
mean(value[t+1 … t+7]) ≤ 0.80 × median(value[t-28 … t-1])
and median(value[t-28 … t-1]) ≥ 5 daily calls or transits
```

The minimum level keeps tiny ports from generating noise. The label is deliberately about **persistence**, not a single bad day: a one-day dip is noise for an operations team; a week below 80% of normal is a reviewable event.

| Split | Period | Labelled rows | Positives | Prevalence | Role |
|---|---|---:|---:|---:|---|
| Train | 2019-01 to 2022-12 | 41,298 | 1,756 | 4.25% | Fit model and calibrator? No — fit only |
| Calibration | 2023 H1 | 5,287 | 167 | 3.16% | Fit isotonic calibration |
| Policy | 2023 H2 | 5,448 | 346 | 6.35% | Select champion and cutoff |
| Test | 2024-01 to 2026-11 | 29,848 | 1,197 | 4.01% | Out-of-time evaluation only |

The test set is never used for fitting, calibration, model selection, or cutoff selection. The last seven days of each node have no forward window and are excluded rather than counted as negatives.

**Coverage caveat:** the minimum-activity rule removes low-volume node-days. Felixstowe has no eligible days; Genoa (867) and Le Havre (1,802) are partial. The model covers 30 of 31 nodes. This is a real limitation, not a rounding detail.

See the [validation protocol](docs/validation_protocol.md) for the full split and leakage controls.

---

## Model evidence

The champion is an **L2 logistic regression** with median imputation, standard scaling, class-balanced weights, and isotonic calibration on 2023 H1. It beat two histogram gradient-boosting candidates on the policy-half PR-AUC.

Out-of-time test, calibrated scores:

| Model | PR-AUC | ROC-AUC | Brier | ECE | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic regression** | **0.093** | **0.727** | **0.0381** | **1.79%** | **11.2%** | **36.0%** |
| Gradient boosting | 0.087 | 0.733 | 0.0374 | 0.89% | — | — |
| Gradient boosting (balanced) | 0.086 | 0.725 | 0.0376 | — | — | — |
| Ablation: no graph | **0.102** | 0.751 | 0.0373 | — | — | — |
| Ablation: no attention | 0.089 | 0.729 | 0.0375 | — | — | — |
| Ablation: core only | 0.088 | 0.724 | 0.0375 | — | — | — |
| Rule: −z7 (policy half) | 0.120 | 0.673 | — | — | 12.5% | 54.9% |

**The honest read:**

- The test PR-AUC is **0.093 against a 4.01% base rate**. That is better than random ranking, but far from a strong classifier.
- The policy-half PR-AUC is **0.161**; the test PR-AUC falls to **0.093**. The ranking weakens out of time.
- A transparent rule that ranks by the current 7-day robust z-score reaches **0.120** on the policy half. The model is about 34% higher, not a step change.
- **Graph features help the ablation, but not the full model.** Removing graph features yields 0.102 test PR-AUC versus 0.088 for core-only; the full model (0.093) does not beat the no-graph variant. The gap is within noise.
- **Attention adds nothing on test.** Removing attention features changes PR-AUC from 0.093 to 0.089. Attention is kept as a cheap, explainable context layer, not because it is the edge.
- **Activity persistence does most of the work.** The top permutation-importance features are `median_28`, `mean_7`, `dependent_ratio_mean`, `dependent_ports`, `mean_28`, `node_hist_mean_log`, `dependent_ratio_min`, `volatility_28`, `node_betweenness`, and `ratio_7`.

![Model quality](reports/figures/model_quality.png)

*Ranking and calibration on the out-of-time test. Calibration is good; discrimination is modest. Both facts matter.*

See the [model card](docs/model_card.md) for the full candidate set, calibration, importance, and failure modes.

---

## Event replay

Each replay model is a class-balanced gradient-boosted classifier refit on data ending **30 days before the event**, so no forward label can reach the shock. The cutoff is chosen on the pre-event window (50% precision target, max-F1 fallback). The replay is deliberately separate from the policy model.

| Event | Node | Cutoff | First alert | Latency | Lead to trough | Max prob |
|---|---|---:|---|---:|---:|---:|
| Suez 2021 | Suez Canal | 0.500 | — | missed | — | 0.087 |
| Shanghai 2022 | Ningbo | 0.078 | 2022-03-29 | 1 d | 60 d | 0.167 |
| Shanghai 2022 | Shanghai | 0.078 | 2022-04-01 | 4 d | 28 d | 0.100 |
| Red Sea 2023 | Bab el-Mandeb | 0.150 | — | missed | — | 0.118 |
| Red Sea 2023 | Suez Canal | 0.150 | — | missed | — | 0.118 |

**What it says:**

- **Shanghai 2022 is detected.** Ningbo alerts one day after onset and 60 days before its trough; Shanghai alerts four days after onset and 28 days before its trough.
- **Suez 2021 is missed.** The blockage lasts seven days; the seven-day label barely registers it, and the event score peaks at 0.087, below the 0.50 event cutoff.
- **Red Sea 2023 is missed at the event cutoff.** The score peaks at 0.118, below 0.15.
- **The result is cutoff-sensitive.** At a common 0.11 cutoff, the Red Sea alerts three days after onset and 21 days before the Bab el-Mandeb trough. Suez is still missed (max 0.087). On the policy test, 0.11 yields 397 episodes at 11.2% precision.
- **Alerts follow onset, not the press release.** The median lead to event start is negative; the value is the lead to the physical trough, not pre-event prediction.

![Event replay](reports/figures/event_replay.png)

*The replay is a stress test, not a promise of clairvoyance. One of three events is caught under the event-specific cutoffs.*

---

## Operating economics

The cost model is deliberately explicit:

| Assumption | Value | Why |
|---|---:|---|
| Annual freight exposure | $500M | Illustrative corridor book |
| Reroutable share | 10% | Only part of the book can be protected |
| Loss rate | 35% | 15% expedite premium + 20% stockout margin |
| Review cost | $2,500 / episode | Analyst time and coordination |
| Minimum lead | 5 days | Below this, no action is assumed |
| Maximum protected days | 14 | Cap on protected disruption |

At the selected **0.1198** cutoff, the test period produces **3,843 alert-days**, **397 episodes**, and **$992.5K** of review. The event replay detects only Shanghai 2022, protecting **$671K**; charging all test review against that one detected event gives a **program net of −$321K**.

The 0.125 sensitivity is slightly stricter: **315 episodes**, **$787.5K** review, **−$116K** program net. The 0.11 watchlist sits on the same test plateau as the selected cutoff (397 episodes, $992.5K) and catches the Red Sea in the event scores, but Shanghai’s lead shrinks to seven days, so protected value does not double.

| Cutoff | Alert-days | Episodes | Episode precision | Recall | Review cost |
|---:|---:|---:|---:|---:|---:|
| 0.050 | 4,515 | 445 | 19.3% | 39.2% | $1.11M |
| 0.110 | 3,843 | 397 | 21.9% | 36.0% | $992K |
| **0.1198** | **3,843** | **397** | **21.9%** | **36.0%** | **$992K** |
| 0.125 | 2,428 | 315 | 25.7% | 24.4% | $788K |
| 0.200 | 656 | 124 | 29.0% | 7.5% | $310K |
| 0.300 | 202 | 54 | 25.9% | 3.8% | $135K |

**The decision:** at these assumptions the program is **not self-funding**. It is a watchlist that needs a human triage layer and a carrier or forwarder pilot before any savings claim. The negative net is a finding, not a footnote.

![Threshold frontier](reports/figures/threshold_frontier.png)

*Alert quality and monitoring cost vs cutoff. The selected cutoff sits on a discrete plateau; a small threshold change moves the queue.*

See the [business case](docs/business_case.md) for the pilot design and the assumption register.

---

## What is measured vs modelled

| Layer | Status | Evidence |
|---|---|---|
| Stress ranking | **Measured** | Out-of-time PR-AUC, ROC-AUC on 29,848 node-days |
| Probability calibration | **Measured** | Brier, ECE, decile calibration |
| Alert queue | **Measured** | 3,843 alert-days → 397 episodes at 0.1198 |
| Event detection | **Measured** | Prequential replay on 3 historical events |
| Review cost | **Modelled** | 397 × $2,500 |
| Protected value | **Modelled** | Exposure × reroutable × loss rate × protected days |
| Program net | **Modelled** | Event value minus all review |
| Live savings | **Not claimed** | No pilot, no booking-level outcomes |

---

## What did not work

- **The model is a weak ranker.** Test PR-AUC 0.093 against a 4.01% base rate is not enough for automated action.
- **Attention is not the edge.** Wikimedia pageviews add no out-of-time lift. They are context, not signal.
- **Graph features are ambiguous.** The no-graph ablation beats the full model on test PR-AUC (0.102 vs 0.093). The graph is useful for explanation and propagation, not proven incremental ranking.
- **Short blockages are missed.** Suez 2021 is a seven-day event that the seven-day label barely registers.
- **Alerts follow onset.** The median lead to event start is negative; the value is the lead to the trough, not pre-event prediction.
- **The economics are negative at the selected cutoff.** Review cost exceeds the protected value of the one detected event.
- **Coverage is uneven.** Felixstowe has no eligible days; Genoa and Le Havre are partial. The model covers 30 of 31 nodes.
- **No TEU, bookings, carrier schedules, inventory, or live pilot.** PortWatch is a public proxy; the corridor is stylised.
- **GDELT was unavailable.** Persistent HTTP 429 from the build environment; documented, not hidden.
- **No hyperparameter search.** The candidate set is fixed to keep the test set untouched. A tuning study is future work, not a claim.

These are documented in the [model card](docs/model_card.md), [data card](docs/data_card.md), and [business case](docs/business_case.md) rather than buried in a notebook.

---

## Architecture

```text
chainsignal/
├── configs/base.yaml                 # corridor, splits, label, model, economics
├── data/
│   ├── raw/                          # git-ignored API pulls + manifest.json
│   └── processed/features.parquet    # 89,621 × 61 feature matrix
├── docs/
│   ├── case_study.md                 # recruiter-facing narrative
│   ├── data_card.md                  # provenance, coverage, biases
│   ├── model_card.md                 # intended use, metrics, limits
│   ├── validation_protocol.md        # splits, leakage controls, economics
│   ├── business_case.md              # user, value levers, pilot design
│   └── adr/                          # public-data and label decisions
├── reports/
│   ├── executive_report.pdf          # five-page decision memo
│   ├── model_metrics.csv             # all candidates × splits
│   ├── threshold_frontier.csv        # alert queue and review cost
│   ├── event_backtest.csv            # prequential event replay
│   ├── economics.json                # selected operating point
│   └── figures/                      # six report figures
├── src/chainsignal/
│   ├── data/                         # PortWatch, pageviews, events
│   ├── features/                     # activity, calendar, graph, labels
│   ├── models/                       # candidates, calibration, metrics
│   ├── eval/                         # event replay, episodes, economics
│   ├── reporting.py                  # figures + PDF
│   ├── dashboard/                    # cockpit pages, charts, and snapshot logic
│   └── app.py                        # Streamlit entry point
└── tests/                            # config, features, metrics, economics, app smoke
```

| Module | Responsibility |
|---|---|
| `data/portwatch.py` | Paginated ArcGIS pulls, per-node caches, checksums |
| `data/attention.py` | Wikimedia pageviews with retries and missing-article handling |
| `data/events.py` | Hazard events → node-day active-event panel |
| `features/build.py` | Activity, calendar, attention, event, and label construction |
| `features/graph.py` | Route graph, betweenness, dependent ports, cross-node risk |
| `models/train.py` | Candidates, isotonic calibration, champion selection, artifacts |
| `eval/backtest.py` | Prequential event replay with a 30-day pre-event buffer |
| `eval/economics.py` | Episode de-duplication, threshold frontier, protected value |
| `reporting.py` | Six figures and a five-page executive PDF |
| `app.py` and `dashboard/` | Seven-view Streamlit cockpit for monitoring, triage, and evaluation |

---

## Quickstart

**Requirements:** Python 3.11+, 4 GB RAM. The full pipeline takes a few minutes on a laptop.

### 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,report]"
$env:PYTHONPATH='src'
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,report]"
export PYTHONPATH=src
```

After installation, run `python -m streamlit run src/chainsignal/app.py` to open the dashboard from the committed artifacts. Data download and model reproduction are optional for dashboard use.

### 2. Download the public data

```powershell
python scripts/download_data.py --config configs/base.yaml
```

This pulls 31 node histories, the port metadata table, the disruption table, and 31 Wikimedia pageview series. Raw files are written to `data/raw/` with a checksum manifest. No API key is required.

### 3. Reproduce the analysis

```powershell
python scripts/build_features.py --config configs/base.yaml
python scripts/train_model.py --config configs/base.yaml
python scripts/run_backtest.py --config configs/base.yaml
python -m chainsignal.reporting --config configs/base.yaml
```

Or use the wrappers:

```powershell
.\run.ps1 all       # data + features + train + backtest + report
.\run.ps1 app       # Streamlit cockpit
.\run.ps1 test      # pytest
.\run.ps1 lint      # ruff
```

### 4. Inspect

```powershell
python -m streamlit run src/chainsignal/app.py
```

Open `http://localhost:8501`. Use the sidebar to choose a historical score date and review cutoff.

| View | Workflow |
|---|---|
| Overview | Check corridor coverage, flagged nodes, and the test-window alert trend at the active cutoff |
| Alert inbox | Search and filter historical episodes, inspect the score timeline, mark reviews for the current session, and export the filtered queue |
| Corridor map | Filter ports and chokepoints by score status, open a node profile, or export the snapshot |
| Node profile | Inspect date-specific scores, vessel activity, and modeled route dependencies, with shareable node URLs and CSV export |
| Event replay | Compare published event cutoffs, in-event alerts, detection latency, and retrospective lead |
| Policy lab | Compare the published policy with an adjustable cutoff, cost per review, and budget across the held-out period |
| Model evidence | Inspect held-out precision–recall, calibration, feature ablations, and the executive report |

The corridor map uses bundled land geometry. [Made with Natural Earth](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/).

### 5. Verify

```powershell
python -m pytest -q
python -m ruff check src tests
```

### Docker

```bash
docker build -t chainsignal .
docker run --rm -p 8501:8501 chainsignal
```

The image ships the processed feature matrix and report artifacts; it does not need the raw API pulls. The Dockerfile is included and CI builds it on GitHub Actions. Local Docker requires WSL2 and is unverified in the current Windows environment.

---

## Documentation

| Document | What it answers |
|---|---|
| [Case study](docs/case_study.md) | Why this problem, how the system works, what the evidence says |
| [Model card](docs/model_card.md) | What the model is for, how it was trained, where it fails |
| [Data card](docs/data_card.md) | Where the data came from, what was removed, what biases remain |
| [Validation protocol](docs/validation_protocol.md) | Splits, leakage controls, label definition, economics |
| [Business case](docs/business_case.md) | Who pays, what changes, how a pilot would run |
| [ADR-0001](docs/adr/0001-public-portwatch-benchmark.md) | Why PortWatch, why a stylised corridor, why public data |
| [ADR-0002](docs/adr/0002-label-choice.md) | Why a 20% / 7-day forward label, and what it misses |
| [Executive report](reports/executive_report.pdf) | Five-page PDF with figures and caveats |

---

## Roadmap

| Horizon | Work | Status |
|---|---|---|
| v0.1 | Public-data pipeline, 61 features, calibrated model, event replay, economics, cockpit, PDF | **Done** |
| Next 4–6 weeks | Booking-level pilot with a forwarder; AIS and port-queue data; label sensitivity (14-day horizon, 15% drop) | Planned |
| Weeks 7–12 | Carrier schedule and TEU data; causal impact design; drift monitoring; Chinese-language executive brief | Planned |
| Semester | Live shadow-mode pilot; alert-cost learning; integration with SilkRoad Lens and RiskBridge | Planned |

The immediate next experiment is **external validation**: a forwarder pilot with booking-level outcomes, not another public proxy.

---

## Skills demonstrated

| Area | Evidence in this repository |
|---|---|
| **AI / machine learning** | Logistic and gradient-boosted candidates, isotonic calibration, permutation importance, ablations, temporal validation |
| **Data science** | 89,621-node-day panel, forward label design, leakage controls, PR-AUC/ROC/Brier/ECE, threshold frontier |
| **IT / engineering** | Typed Python package, 22 tests, Ruff, CI, Dockerfile, Streamlit, deterministic report generation |
| **Economics** | Review-cost model, protected-value model, break-even, threshold economics, explicit assumptions |
| **Business / consulting** | Executive memo, event replay, pilot design, measured-vs-modelled boundary, negative-result communication |
| **China / global supply chains** | China–EU container corridor, 21 ports, 10 chokepoints, Suez/Shanghai/Red Sea case studies |

---

## About

ChainSignal is the third project in a portfolio for Tsinghua University’s IMIS program. It is a **supporting feasibility study**, not a flagship product claim. The portfolio spans AI, data science, IT, economics, and business, with a focus on China’s digital economy and global supply chains.

The companion flagships are **SilkRoad Lens** (cross-border demand forecasting and inventory) and **RiskBridge** (SME credit risk and policy). ChainSignal applies the same standard to corridor visibility: public data, honest validation, and a decision-ready output.

This repository is a decision-support demo, not a production early-warning system. A human analyst must review alerts; the model should not trigger automated rerouting or purchasing.

---

## Citation

```bibtex
@misc{chainsignal2026,
  title  = {ChainSignal: Public-Data Corridor Early Warning for Ports and Chokepoints},
  author = {{ChainSignal Project}},
  year   = {2026},
  note   = {Open-source portfolio case study}
}
```

If you use the underlying data, cite the sources:

```bibtex
@misc{imfportwatch2026,
  author    = {{International Monetary Fund}},
  title     = {PortWatch},
  year      = {2026},
  url       = {https://portwatch.imf.org/}
}

@misc{wikimediapageviews2026,
  author    = {{Wikimedia Foundation}},
  title     = {Wikimedia Pageviews API},
  year      = {2026},
  url       = {https://wikimedia.org/api/rest_v1/}
}
```

## License

Code and documentation: MIT. Data: public source terms, not redistributed. See [LICENSE](LICENSE) and the [data card](docs/data_card.md).

---

<div align="center">

**A heat map is not a warning. The calibrated probability, the review queue, and the missed event are the warning.**

</div>
