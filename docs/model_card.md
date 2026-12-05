# Model Card: ChainSignal

**Version:** 0.1.0  
**Date:** 2026-12-05  
**Model:** L2 logistic regression with isotonic calibration  
**Target:** 7-day forward activity drop on a 31-node China–EU container corridor

---

## 1. Model details

| Item | Value |
|---|---|
| Developed by | ChainSignal Project |
| Model type | Binary node-day stress classifier with a separate review cutoff |
| Champion | L2 logistic regression, class-balanced |
| Pre-processing | Median imputation, standard scaling |
| Calibration | Isotonic regression on 2023 H1 |
| Champion selection | Policy-half PR-AUC |
| Operating cutoff | 0.1198 |
| Cutoff rule | Maximum F1; the 50% precision floor is unreachable |
| Input | 61 numeric node-day features |
| Output | Calibrated probability of a 7-day forward drop, alert flag, review episode |
| Version | 0.1.0 (portfolio feasibility study) |

The model is a **public-data feasibility study**, not a production early-warning system. It ranks node-days on a stylised corridor. It does not forecast TEU, bookings, prices, or carrier schedules, and it has not been validated in a live operations setting.

### 1.1 Why logistic regression

The candidate set included two histogram gradient-boosted models and three ablations. Logistic regression won on the policy-half PR-AUC (0.161 versus 0.120 for the unweighted GBM and 0.119 for the balanced GBM). With 41,298 training rows and a 4.25% positive rate, a regularised linear model is a reasonable champion: it is stable, calibrated, and easy to explain. The result is not a claim that logistic regression is universally better; it is the model that survived this temporal split.

### 1.2 Hyperparameters

| Component | Setting |
|---|---|
| Imputer | Median |
| Scaler | StandardScaler |
| Penalty | L2 |
| `class_weight` | `balanced` |
| `max_iter` | 2,000 |
| `random_state` | 42 |
| Calibrator | `IsotonicRegression(out_of_bounds="clip")` |

The GBM candidates used `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2_regularization=1.0`, and no early stopping. There was **no hyperparameter search**; the candidate set was fixed to keep the test set untouched. A tuning study is future work.

---

## 2. Intended use

### 2.1 Primary use

- Demonstrate a complete public-data corridor-monitoring workflow: ingestion, feature engineering, temporal validation, calibration, alert de-duplication, event replay, and review-cost economics.
- Support a **shadow-mode pilot** in which alerts are logged and triaged by an analyst but do not trigger automated rerouting or purchasing.
- Provide a reproducible benchmark for comparing a transparent rule, a linear model, and gradient boosting on the same forward label.

### 2.2 Out-of-scope use

- **Automated rerouting, booking changes, or inventory decisions.** The model is a weak ranker and has no booking-level outcomes.
- **Production early warning.** There is no live data feed, no latency SLA, no drift monitoring, and no human-factors study.
- **TEU, freight-rate, or revenue forecasting.** Port calls are not containers, and the corridor is stylised.
- **Causal claims.** The model does not estimate the effect of a disruption on transit time, cost, or stockouts.
- **China-specific policy or investment advice.** The corridor includes Chinese ports, but the data is global AIS-derived port activity, not a Chinese customs or carrier dataset.
- **Fairness or protected-class analysis.** The data has no person-level attributes.

---

## 3. Training data

| Split | Period | Labelled rows | Positives | Prevalence | Role |
|---|---|---:|---:|---:|---|
| Train | 2019-01 to 2022-12 | 41,298 | 1,756 | 4.25% | Fit model |
| Calibration | 2023 H1 | 5,287 | 167 | 3.16% | Fit isotonic calibrator |
| Policy | 2023 H2 | 5,448 | 346 | 6.35% | Select champion and cutoff |
| Test | 2024-01 to 2026-11 | 29,848 | 1,197 | 4.01% | Out-of-time evaluation only |

The test set is never used for fitting, calibration, model selection, or cutoff selection. The last seven days of each node have no forward window and are excluded rather than counted as negatives. The raw panel has 89,548 node-days; the feature grid has 89,621; 81,881 rows are labelled.

Coverage is uneven: Felixstowe has no eligible days, Genoa has 867, and Le Havre has 1,802. The model covers 30 of 31 nodes. See the [data card](data_card.md) for provenance and missingness.

---

## 4. Label

A node-day is positive when:

```text
mean(value[t+1 ... t+7]) <= 0.80 * median(value[t-28 ... t-1])
and median(value[t-28 ... t-1]) >= 5
```

The label is about **persistence**, not a one-day dip. The 7-day horizon matches a weekly review cadence. The 20% drop is large enough to be operationally meaningful and frequent enough to learn from; a 30% threshold was too rare, and 14/21-day horizons reduced the positive count. The minimum level of 5 keeps tiny ports from generating noise.

The label is deliberately simple and auditable. It is not a ground-truth disruption label: a port can be disrupted without a 20% drop in calls, and a drop can occur without a disruption. The event replay is a separate stress test.

See [ADR-0002](adr/0002-label-choice.md) for the alternatives and consequences.

---

## 5. Features

The 61 features fall into six groups:

| Group | Examples | What it captures |
|---|---|---|
| Activity | `median_28`, `mean_7`, `ratio_7`, `z_7`, `volatility_28` | Level, trend, and persistence of port calls or transits |
| Calendar | `days_to_cny`, `is_golden_week`, `is_year_end`, `doy_sin`, `doy_cos` | Chinese New Year, Golden Week, year-end, seasonality |
| Attention | `log_views`, `attention_z_7`, `attention_spike`, `attention_trend` | Public salience from Wikimedia pageviews |
| Events | `active_events`, `events_last_7d`, `max_alert_rank` | Natural-hazard events in force or recently started |
| Node / region | `is_chokepoint`, region one-hots | Structural differences across node types |
| Graph / corridor | `node_betweenness`, `dependent_ports`, `route_risk_max`, `dependent_ratio_mean`, `corridor_stress_count`, `cape_ratio`, `suez_ratio`, `bab_ratio` | Cross-node exposure and route propagation |

All features are computed from data at or before the node-day. The forward label is the only variable that looks ahead. Graph features are static or use same-day cross-node values; they do not use future labels. Event features are active-event indicators, not event outcomes.

The feature matrix is in `data/processed/features.parquet`; the exact list is in `data/processed/feature_columns.json`.

---

## 6. Model selection

Champion selection used **policy-half PR-AUC only**:

| Candidate | Policy PR-AUC | Policy ROC-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|
| **Logistic regression** | **0.1607** | 0.7248 | **0.0930** | 0.7269 |
| Gradient boosting | 0.1204 | 0.7127 | 0.0869 | 0.7329 |
| Gradient boosting (balanced) | 0.1193 | 0.7202 | 0.0859 | 0.7248 |
| Ablation: no graph | 0.1490 | 0.7395 | 0.1018 | 0.7509 |
| Ablation: no attention | 0.1463 | 0.7455 | 0.0885 | 0.7294 |
| Ablation: core only | 0.1324 | 0.7296 | 0.0885 | 0.7239 |
| Rule: `-z_7` | 0.1196 | 0.6729 | — | — |

The ablations are diagnostic, not champion candidates. The no-graph GBM has a higher policy PR-AUC than the full GBM and a higher test PR-AUC than the champion, but it is still below the champion on the policy half. The result is ambiguous: graph features help the GBM relative to core-only, but the full model does not beat the no-graph variant on test. The graph is useful for explanation and propagation, not proven incremental ranking.

The rule baseline is transparent: rank by how far the 7-day mean sits below its 28-day median in robust standard deviations (`-z_7`). On the policy half it reaches PR-AUC 0.120, about 25% below the champion's 0.161. That is a real but not decisive margin. A complex model has to earn its place, and here it earns a modest one.

---

## 7. Calibration and performance

### 7.1 Out-of-time test (calibrated)

| Metric | Value |
|---|---:|
| Rows | 29,848 |
| Positives | 1,197 |
| Prevalence | 4.01% |
| PR-AUC | 0.0930 |
| ROC-AUC | 0.7269 |
| Brier score | 0.0381 |
| ECE (10 quantile bins) | 1.79% |
| Precision at 0.1198 | 11.2% |
| Recall at 0.1198 | 36.0% |
| F1 at 0.1198 | 0.1710 |
| Alert rate | 12.9% |
| Alert-days | 3,843 |

The model is a **weak ranker**. PR-AUC 0.093 against a 4.01% base rate is better than random, but far from a strong classifier. ROC-AUC 0.727 is moderate. Calibration error is modest (ECE 1.79%), but the model **under-predicts the level**: mean predicted 3.40% versus 4.01% observed. The probabilities are directionally usable, not production-calibrated.

### 7.2 Policy versus test

| Metric | Policy (2023 H2) | Test (2024–2026) |
|---|---:|---:|
| PR-AUC | 0.1607 | 0.0930 |
| ROC-AUC | 0.7248 | 0.7269 |
| Brier | 0.0574 | 0.0381 |
| ECE | 3.18% | 1.79% |
| Precision | 18.5% | 11.2% |
| Recall | 35.8% | 36.0% |
| Alert rate | 12.3% | 12.9% |

The ranking weakens out of time: policy PR-AUC 0.161 falls to 0.093 on test. The alert rate is stable, but precision falls. This is the central honest result: the policy window flatters the model, and the later test window does not.

### 7.3 Calibration by split

| Split | Mean predicted | Observed | Brier | ECE |
|---|---:|---:|---:|---:|
| Calibration (2023 H1) | 3.16% | 3.16% | 0.0273 | <0.01% |
| Policy (2023 H2) | 3.33% | 6.35% | 0.0574 | 3.18% |
| Test (2024–2026) | 3.40% | 4.01% | 0.0381 | 1.79% |

The calibration split is near-perfect by construction because the isotonic map is fit on it. The policy and test rows are the meaningful checks. Test calibration error is modest, but the model under-predicts the level; the policy window under-predicts it more sharply.

---

## 8. Ablations and feature importance

### 8.1 Ablations

| Variant | Test PR-AUC | Test ROC-AUC | Interpretation |
|---|---:|---:|---|
| Full model | 0.0930 | 0.7269 | Champion |
| No graph | 0.1018 | 0.7509 | Graph features do not help out of time |
| No attention | 0.0885 | 0.7294 | Attention adds no lift |
| Core only | 0.0885 | 0.7239 | Core activity features carry the signal |

The no-graph variant is the best test ranker, but it was not the champion because champion selection used the policy half, where the full logistic model won. This is a useful warning: a single split can pick a model that does not generalise best. A production study should use nested temporal validation and a pre-registered selection rule.

### 8.2 Permutation importance

Top 10 features on a 12,000-row test sample, scored by average precision:

| Rank | Feature | Mean importance |
|---:|---|---:|
| 1 | `median_28` | 0.0405 |
| 2 | `mean_7` | 0.0300 |
| 3 | `dependent_ratio_mean` | 0.0194 |
| 4 | `dependent_ports` | 0.0172 |
| 5 | `mean_28` | 0.0147 |
| 6 | `node_hist_mean_log` | 0.0120 |
| 7 | `dependent_ratio_min` | 0.0118 |
| 8 | `volatility_28` | 0.0084 |
| 9 | `node_betweenness` | 0.0058 |
| 10 | `ratio_7` | 0.0040 |

`ratio_7` is **not** the dominant feature. The model relies most on the level and persistence of activity (`median_28`, `mean_7`, `mean_28`), then on graph exposure (`dependent_ratio_mean`, `dependent_ports`, `dependent_ratio_min`, `node_betweenness`). That is a more credible story than a single "anomaly ratio" feature, and it is consistent with the weak-but-real ranking signal.

Permutation importance is correlational and can be unstable with correlated features. It is a diagnostic, not a causal attribution.

---

## 9. Event replay

The event replay is **separate from the policy model**. For each event, a class-balanced gradient-boosted classifier is refit on data ending **30 days before the event start**, with a 120-day calibration window ending at the same cutoff. The cutoff is chosen on that pre-event calibration window (50% precision floor, max-F1 fallback). This prevents any forward label from reaching the shock.

| Event | Node | Cutoff | First alert | Latency | Lead to trough | Max probability |
|---|---|---:|---|---:|---:|---:|
| Suez 2021 | Suez Canal | 0.500 | — | missed | — | 0.087 |
| Shanghai 2022 | Ningbo | 0.078 | 2022-03-29 | 1 d | 60 d | 0.167 |
| Shanghai 2022 | Shanghai | 0.078 | 2022-04-01 | 4 d | 28 d | 0.100 |
| Red Sea 2023 | Bab el-Mandeb | 0.150 | — | missed | — | 0.118 |
| Red Sea 2023 | Suez Canal | 0.150 | — | missed | — | 0.118 |

**What the replay says:**

- **Shanghai 2022 is detected.** Ningbo alerts one day after onset and 60 days before its trough; Shanghai alerts four days after onset and 28 days before its trough. The corridor first alert is 2022-03-29, one day after onset.
- **Suez 2021 is missed.** The blockage lasts seven days, the 7-day label barely registers it, and the event score peaks at 0.087, below the 0.500 event cutoff.
- **Red Sea 2023 is missed at the event cutoff.** The score peaks at 0.118, below 0.150.
- **The result is cutoff-sensitive.** At a common 0.11 cutoff applied retrospectively, the Red Sea alerts on 2023-12-21 (three days after onset) and 21 days before the Bab el-Mandeb trough. Shanghai's first alert moves to 2022-04-22 (25 days after onset), seven days before its trough. Suez is still missed.
- **Alerts follow onset, not the press release.** The median lead to event start is **−2.5 days** across the five event-node pairs. The value is the lead to the physical trough, not pre-event prediction.

The replay detects **1 of 3 events** at the corridor level and **2 of 5 event-node pairs**. That is the honest headline. A watchlist can still be useful after onset, but it is not a pre-event warning system.

---

## 10. Operating economics

The economics are illustrative:

| Assumption | Value |
|---|---:|
| Annual freight exposure | $500M |
| Reroutable share | 10% |
| Loss rate | 35% (15% expedite + 20% stockout margin) |
| Review cost | $2,500 per episode |
| Minimum lead | 5 days |
| Maximum protected days | 14 |

At the selected 0.1198 cutoff:

| Metric | Value |
|---|---:|
| Alert-days | 3,843 |
| Review episodes | 397 |
| Hit episodes | 87 |
| Episode precision | 21.9% |
| Review cost | $992,500 |
| Event protected value (Shanghai only) | $671,233 |
| Event review cost | $32,500 |
| Event net | $638,733 |
| Program net | **−$321,267** |

The program net charges all test review against the one detected event. At 0.125, review falls to $787,500 and the program net is −$116,267. At 0.11, review is $992,500 and the Red Sea is caught in the retrospective event scores, but Shanghai's lead shrinks to seven days, so protected value does not double. At 0.20, review is $310,000 but no replayed event is caught at that cutoff.

The negative net is a finding, not a footnote. Under these assumptions, the program is not self-funding. It is a watchlist that needs a human triage layer and a pilot with booking-level outcomes before any savings claim.

---

## 11. Limitations and risks

### 11.1 Statistical

- **Weak discrimination.** Test PR-AUC 0.093 against a 4.01% base rate is not enough for automated action.
- **Temporal degradation.** Policy PR-AUC 0.161 falls to 0.093 on test.
- **Single split.** One train/calibration/policy/test split can select a model that does not generalise best. Nested temporal validation is future work.
- **No hyperparameter search.** The candidate set is fixed; a tuning study could change the ranking.
- **Label sensitivity.** A 20% / 7-day label misses short blockages and may over-count persistent low-activity periods. A 15% / 14-day label is a planned sensitivity.
- **Overlapping labels.** Forward windows overlap, so node-days are not independent. Metrics are descriptive, not inferential.
- **No uncertainty intervals.** The report does not include bootstrap intervals for PR-AUC or episode precision. Add them before a formal evaluation.

### 11.2 Data

- **Port calls are not TEU.** The target is a physical-activity proxy.
- **Stylised corridor.** The 31 nodes are a research design, not a carrier's service string.
- **Coverage gaps.** Felixstowe has no eligible days; Genoa and Le Havre are partial; some chokepoints have fewer labelled days.
- **Interpolation.** Up to two missing days are interpolated; this can smooth over real short disruptions.
- **Attention is salience.** Wikimedia pageviews are not demand, sentiment, or news coverage.
- **Natural hazards only.** The disruption table does not cover geopolitical events, strikes, or carrier schedule changes.
- **No booking-level data.** There is no way to link an alert to a shipment, cost, or service level.

### 11.3 Operational

- **No live feed.** The pipeline is batch and reproducible, not scheduled.
- **No latency SLA.** PortWatch update timing is not modelled.
- **No drift monitoring.** PSI and calibration monitoring are proposed, not implemented as alerts.
- **No human-factors study.** The review-cost model assumes a fixed $2,500 per episode; real analyst time varies.
- **No integration.** The app reads committed artefacts; it does not connect to a TMS, ERP, or carrier API.

### 11.4 Ethical and legal

- **No protected attributes.** The data has no person-level attributes, so no fairness analysis is possible.
- **No causal claims.** Do not use the model to claim that a port call caused a delay or a cost.
- **Public-source terms.** Check IMF PortWatch and Wikimedia terms before redistribution.
- **No investment advice.** The economics are a planning illustration, not a forecast of returns.

---

## 12. Monitoring

A shadow-mode pilot should monitor:

| Metric | Green | Amber | Red |
|---|---|---|---|
| Test PR-AUC (rolling) | ≥ 0.09 | 0.06–0.09 | < 0.06 |
| Calibration ECE | < 0.02 | 0.02–0.05 | > 0.05 |
| Alert rate | 8–15% | 15–25% | > 25% |
| Episode precision | ≥ 20% | 12–20% | < 12% |
| Event recall (replay set) | ≥ 1/3 | 1/3 | 0/3 |
| Data freshness | < 2 days | 2–7 days | > 7 days |
| Feature PSI (top 10) | < 0.10 | 0.10–0.25 | > 0.25 |

These are proposed triggers, not performance claims. They should be agreed with the operations team before a pilot starts. A drift in the alert rate is often the first sign that the score distribution has moved.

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

The pipeline writes `reports/model_metrics.csv`, `test_predictions.parquet`, `policy_predictions.parquet`, `threshold_frontier.csv`, `event_backtest.csv`, `event_value.csv`, `economics.json`, `feature_importance.csv`, `pr_curve.csv`, and `model.joblib`. The app and PDF read only those artefacts.

Library versions used for the committed run: scikit-learn 1.9.1, pandas 3.0.6. The report records the exact versions in `reports/run_metadata.json`.

---

## 14. Citation

If you reference this model, cite the project via [CITATION.cff](../CITATION.cff). The underlying data sources are IMF PortWatch and Wikimedia Pageviews.

---

*This model card is part of a portfolio feasibility study. It is not a regulatory model documentation package and it does not certify the model for production use.*
