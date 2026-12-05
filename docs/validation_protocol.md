# Validation Protocol: ChainSignal

**Version:** 0.1.0  
**Purpose:** Define the evidence standard for a public-data corridor early-warning feasibility study.

---

## 1. Question

Can public daily port-call and chokepoint-transit data produce a calibrated, actionable signal of a persistent activity drop on a China–EU container corridor?

The question has three parts:

1. **Ranking:** does the model rank future stress node-days above normal node-days?
2. **Timing:** does an alert arrive early enough to support a review before the physical trough?
3. **Value:** is the review queue cheap enough to justify itself under explicit assumptions?

A model that ranks well but alerts after the trough is not an early-warning system. A model that alerts early but fires everywhere is not a decision tool. The protocol evaluates all three.

---

## 2. Temporal design

| Split | Period | Labelled rows | Positives | Prevalence | Use |
|---|---|---:|---:|---:|---|
| Train | 2019-01 to 2022-12 | 41,298 | 1,756 | 4.25% | Fit candidate models |
| Calibration | 2023 H1 | 5,287 | 167 | 3.16% | Fit isotonic calibrators |
| Policy | 2023 H2 | 5,448 | 346 | 6.35% | Select champion and cutoff |
| Test | 2024-01 to 2026-11 | 29,848 | 1,197 | 4.01% | Out-of-time evaluation only |

The split is temporal, not random. A random split would leak future information through overlapping windows and shared corridor conditions. The test set is never used for fitting, calibration, model selection, or cutoff selection.

The calibration and policy halves are both from 2023. They are separated because isotonic calibration and cutoff selection are different tasks. The calibration half fits the map from raw score to probability; the policy half chooses the operating point. Using the same rows for both would overstate the calibration and the cutoff.

---

## 3. Label

A node-day `t` is positive when:

```text
mean(value[t+1 ... t+7]) <= 0.80 * median(value[t-28 ... t-1])
and median(value[t-28 ... t-1]) >= 5
```

Implementation:

```python
baseline = value.rolling(28, min_periods=14).median().shift(1)
forward = value.rolling(7, min_periods=7).mean().shift(-7)
valid = baseline >= 5
valid_forward = forward.notna()
label = ((forward <= 0.8 * baseline) & valid & valid_forward).astype(float)
label[~valid | ~valid_forward] = np.nan
```

Key properties:

- **Forward-looking:** the label uses `t+1` to `t+7`, never `t` or earlier.
- **Persistence:** a one-day dip does not trigger the label; the 7-day mean must be at least 20% below the trailing median.
- **Eligibility:** a baseline below 5 calls/transits is too noisy and is left unlabelled.
- **Tail:** the last seven days of each node have no complete forward window and are `NaN`, not zero. This was a corrected bug: the earlier build counted the unknown tail as negatives.
- **No look-ahead in the baseline:** the trailing median is shifted one day, so the current day is not in its own baseline.

The label is a **proxy for operational stress**, not a ground-truth disruption. A port can be disrupted without a 20% drop; a drop can occur without a disruption. The event replay is the external stress test.

### 3.1 Why 20% / 7 days

- A 30% drop was too rare in the pilot data, producing too few positives to train and evaluate.
- A 14- or 21-day horizon reduced the positive count and blurred the timing of the event.
- A 7-day horizon matches a weekly operations review and gives the model a window that is long enough to be persistent but short enough to be actionable.

These are design choices, not universal truths. A production study should test 15% / 7-day, 20% / 14-day, and event-specific labels.

---

## 4. Features and timing

All features are computed from information available at or before the node-day:

| Group | Timing |
|---|---|
| Activity | Rolling windows ending at `t`; ratios and z-scores use `t` and earlier |
| Calendar | Known in advance |
| Attention | Pageviews ending at `t`; missing days filled with zero |
| Events | Active hazards on `t`; starts in the trailing 7 days |
| Graph | Static route structure and same-day cross-node values |
| Corridor | Same-day ratios and stress counts |

No feature uses `t+1` or later. The forward label is the only look-ahead variable. The model does not use future event outcomes, future port calls, or the test period.

The graph features are built from the configured route dependencies, not from estimated trade flows. `node_betweenness` and `dependent_ports` are structural. `route_risk_*` and `dependent_ratio_*` propagate same-day activity across the graph. `cape_ratio`, `suez_ratio`, and `bab_ratio` compare chokepoint activity; `cape_minus_suez` captures diversion.

The event features use the PortWatch natural-hazard table. The table is historical, but a row is only "active" on days inside the event window. For a given node-day, the feature does not know when the event will end. This is not a perfect real-time feed, but it does not leak the forward label.

---

## 5. Leakage controls

| Risk | Control |
|---|---|
| Random split leaks future | Temporal split by date |
| Overlapping labels leak across folds | Train/calibration/policy/test are disjoint periods |
| Current day in its own baseline | Baseline shifted one day |
| Forward window includes test | Test rows are scored, never fitted |
| Calibration fitted on test | Isotonic fit on 2023 H1 only |
| Cutoff tuned on test | Cutoff selected on 2023 H2 only |
| Event replay sees the shock | Model refit on data ending 30 days before event start |
| Event replay cutoff sees the shock | Cutoff selected on a pre-event calibration window |
| Tail counted as negative | Last 7 days per node are `NaN` |
| Target encoding | None used |
| Feature selection on test | None; the candidate set is fixed before test |

The event replay has an additional safeguard: the training window ends **30 days before the event**, and the 120-day calibration window also ends 30 days before the event. A 7-day forward label at the last training row therefore resolves at most 23 days before the event. The replay window starts 21 days before the event for the pre-event diagnostic, but the model and cutoff are frozen before that window.

---

## 6. Candidates and selection

The candidate set is fixed:

1. L2 logistic regression, class-balanced, median imputation, standard scaling.
2. Histogram gradient boosting, unweighted.
3. Histogram gradient boosting, class-balanced.
4. Ablation: core activity + calendar + event + region, no graph or attention.
5. Ablation: full features minus attention.
6. Ablation: full features minus graph.
7. Rule baseline: rank by `-z_7`.

The champion is selected on **policy-half PR-AUC** among the three full candidates. Ablations and the rule are diagnostic; they do not compete for the champion slot. PR-AUC is the primary ranking metric because the positive rate is low (3–6%) and accuracy would be misleading.

The cutoff is selected on the policy half with `choose_threshold`:

- Target precision: 50%.
- If any threshold clears 50% precision, choose the highest-recall one.
- Otherwise, choose the maximum-F1 threshold.

The 50% precision floor is unreachable on this data, so the selected rule is **max-F1** at **0.1198**. This is a fallback, not a success. A production study should set the cutoff from an explicit cost function, not from F1.

---

## 7. Metrics

### 7.1 Ranking

- **PR-AUC:** primary; sensitive to the positive class.
- **ROC-AUC:** secondary; useful for comparison but optimistic under imbalance.
- **Lift at 10%:** positive rate in the top decile divided by prevalence.

### 7.2 Calibration

- **Brier score:** mean squared error of the probability.
- **ECE:** weighted absolute difference between predicted and observed rates across 10 quantile bins.
- **Mean predicted vs observed:** detects level bias that ECE can hide.

### 7.3 Operating point

- **Precision, recall, F1** at the selected cutoff.
- **Alert rate and alert-days.**
- **Episode count, hit episodes, episode precision.**
- **Review cost:** episodes × $2,500.

### 7.4 Event replay

- **Detected:** at least one alert inside the event window.
- **Detection latency:** days from event start to first alert.
- **Lead to trough:** days from first alert to the minimum forward mean inside the event.
- **Lead to start:** days from first alert to event start; negative means the alert follows onset.
- **Alert-days in event** and **precision in event**.

The replay reports both event-level and node-level results. A corridor can be "detected" because one node alerts, even if another node does not.

### 7.5 Economics

- **Protected value:** daily exposure × reroutable share × loss rate × protected days.
- **Review cost:** episodes × $2,500.
- **Program net:** event protected value minus all test review.
- **Threshold frontier:** alert volume, episode precision, and review cost across cutoffs.

The economics are illustrative. They are not audited savings, and they are not a substitute for a pilot.

---

## 8. Alert episodes

A raw alert-day is not a review task. Consecutive alert-days on the same node are collapsed into an **episode**:

- A new episode starts when the gap from the previous alert-day is at least 7 calendar days.
- An episode is a **hit** if any label in the first 7 calendar days from the episode start is positive.
- Episode precision is hit episodes divided by all episodes.

This de-duplication matters. At 0.1198, 3,843 alert-days collapse into 397 episodes, an average of about 9.7 alert-days per episode. Charging $2,500 per alert-day would overstate the review cost by an order of magnitude.

The 7-day gap matches the forward label horizon. It is a design choice, not a universal rule. A production system should tune the gap to the analyst workflow and the event duration.

---

## 9. Event replay

The event replay is a **separate model**, not the policy model applied to history. For each event:

1. Train a class-balanced GBM on data up to `event_start - 30 days`.
2. Calibrate on the 120 days ending at `event_start - 30 days`.
3. Choose an event-specific cutoff on that calibration window (50% precision floor, max-F1 fallback).
4. Score the event window from 21 days before start to 14 days after end.
5. Report the first alert, latency, lead to trough, and alert-days.

The event-specific cutoff is important. A single global cutoff would either miss the Red Sea or over-alert on Shanghai. The replay reports the cutoff for each event, and the common-0.11 sensitivity is a retrospective diagnostic, not the policy.

Events:

| Event | Window | Nodes | Why it matters |
|---|---|---|---|
| Suez 2021 | 2021-03-23 to 2021-03-29 | Suez Canal | Short blockage; tests whether a 7-day label can see a one-week shock |
| Shanghai 2022 | 2022-03-28 to 2022-05-31 | Shanghai, Ningbo | Long lockdown; tests persistence and cross-port propagation |
| Red Sea 2023 | 2023-12-18 to 2024-06-30 | Bab el-Mandeb, Suez | Route diversion; tests a long event with a Cape of Good Hope substitution |

The event list is hand-specified in `configs/base.yaml`. It is not a comprehensive disruption catalog. A production study should pre-register the event set and include null events.

---

## 10. Economics assumptions

| Assumption | Value | Rationale |
|---|---:|---|
| Annual freight exposure | $500M | Illustrative corridor book |
| Reroutable share | 10% | Only part of the book can be protected |
| Expedite premium | 15% | Cost of expediting the reroutable share |
| Stockout margin loss | 20% | Margin lost on unmet demand |
| Loss rate | 35% | 15% + 20% |
| Review cost | $2,500 / episode | Analyst time and coordination |
| Minimum lead | 5 days | Below this, no action is assumed |
| Maximum protected days | 14 | Cap on protected disruption |

The value formula is:

```text
daily_exposure = annual_exposure / 365
protected_value = daily_exposure * reroutable_share * loss_rate * protected_days
```

`protected_days` is the minimum of the event duration and 14, but only if the event is detected and the lead to trough is at least 5 days. Otherwise it is zero.

These assumptions are deliberately simple. They make the decision logic auditable and the sensitivity easy to compute. They are not a forecast of savings.

---

## 11. Sensitivity and robustness

The committed analysis includes:

- **Threshold frontier:** 0.05 to 0.90, including the selected cutoff and 0.125.
- **Model candidates:** logistic, GBM, balanced GBM, three ablations, rule baseline.
- **Event cutoffs:** per-event, plus a common-0.11 retrospective diagnostic.
- **Coverage:** 30 of 31 nodes; Felixstowe excluded, Genoa and Le Havre partial.
- **Label tail:** last 7 days excluded, not counted as negatives.
- **Calibration:** isotonic on 2023 H1, evaluated on policy and test.

Planned but not committed:

- 15% / 7-day and 20% / 14-day label sensitivity.
- Bootstrap intervals for PR-AUC and episode precision.
- Nested temporal validation for model selection.
- A null-event set for false-positive calibration.
- A live pilot with booking-level outcomes.

---

## 12. What would invalidate the result

The current result would be weakened or overturned by:

1. **A label sensitivity study** showing that the ranking is an artefact of the 20% / 7-day threshold.
2. **A null-event replay** showing that the model alerts just as often before non-events.
3. **A booking-level pilot** showing that alerts do not precede operational delays or costs.
4. **A data revision** that changes the 2024–2026 activity series materially.
5. **A leakage audit** finding that a feature uses future information.
6. **A drift study** showing that the policy-half result does not survive a different temporal split.

The project reports these as open risks, not as resolved questions.

---

## 13. Reproducibility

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

Artefacts:

| File | Contents |
|---|---|
| `reports/model_metrics.csv` | All candidates × splits |
| `reports/test_predictions.parquet` | Test scores, labels, features |
| `reports/policy_predictions.parquet` | Policy scores, labels, features |
| `reports/threshold_frontier.csv` | Alert queue and review cost |
| `reports/event_backtest.csv` | Event replay summary |
| `reports/event_value.csv` | Protected value and review cost |
| `reports/economics.json` | Selected operating point |
| `reports/feature_importance.csv` | Permutation importance |
| `reports/pr_curve.csv` | Precision-recall curve |
| `reports/run_metadata.json` | Versions and selected threshold |

---

*This protocol is part of a portfolio feasibility study. It is designed to make the evidence inspectable, including the parts that argue against the model.*
