# Case Study: ChainSignal

**A rigorous feasibility study of public-data early warning on a China–EU container corridor.**

---

## Executive summary

Supply-chain visibility has a measurement problem and a decision problem. The measurement problem is whether a public signal actually precedes a physical disruption. The decision problem is whether an alert is worth an analyst's time. Most corridor dashboards answer neither: they show a heat map and leave the interpretation to the viewer.

ChainSignal answers both with a reproducible pipeline. It ingests IMF PortWatch daily port calls and chokepoint transits, enriches them with Wikimedia attention and natural-hazard events, builds 61 node-day features on a 31-node China–EU corridor, and trains a calibrated model to rank a 7-day forward activity drop. It then collapses alert-days into review episodes, prices them at $2,500 each, and replays three historical shocks with models that never see the event.

The result is deliberately uncomfortable. On a 2024–2026 out-of-time test, the champion logistic regression reaches **PR-AUC 0.093** against a **4.01%** base rate, with **ROC-AUC 0.727**, **Brier 0.0381**, and **ECE 1.79%**. At the selected **0.1198** cutoff it catches **36.0%** of stress onsets at **11.2%** precision, producing **3,843 alert-days** that collapse into **397 review episodes**. The event replay detects **Shanghai 2022** but misses **Suez 2021** and the **Red Sea 2023** at the event-specific cutoffs. At **$2,500** per episode, the test queue costs **$992.5K**; the one detected event protects **$671K**, so the program net is **−$321K**.

That is the point of the project. A weak signal can still be a useful watchlist, but it cannot be sold as a standalone early-warning product. The repository makes the entire chain inspectable: the data, the label, the split, the calibration, the event replay, the cost model, and the failure.

---

## 1. The problem

A container booking from China to Europe crosses a sequence of ports and chokepoints. The operations team sees its own bookings and carrier updates. It does not see the whole corridor. A blockage at Suez, a lockdown at Shanghai, or a Red Sea diversion changes transit time and cost before it appears in quarterly financials.

The useful questions are:

1. **Which node is under stress?** A port call is a physical event, not a sentiment score.
2. **How early do we know?** A late alert is a post-mortem, not a decision.
3. **Is the review worth it?** Every alert consumes analyst time; a queue that fires everywhere is not a signal.
4. **What does the evidence actually support?** A weak ranker can be a watchlist; it cannot be an automated action system.

ChainSignal treats those questions as the deliverable, not as caveats at the end.

---

## 2. The corridor and the data

The corridor is a **stylised China–EU container route** with 31 nodes:

- **21 ports:** Shanghai, Ningbo, Shekou (Shenzhen), Qingdao, Xiamen, Tianjin, Hong Kong, Singapore, Port Klang, Tanjung Pelepas, Colombo, Jebel Ali, Piraeus, Rotterdam, Antwerp, Hamburg, Felixstowe, Le Havre, Valencia, Genoa, Busan.
- **10 chokepoints:** Suez, Bab el-Mandeb, Malacca, Hormuz, Cape of Good Hope, Gibraltar, Dover, Taiwan, Korea, Luzon.

The route is a research design, not a carrier's actual service string. It is encoded as the chokepoints a shipment from each port must transit to reach Europe. The graph is used for exposure features, not routing optimisation.

| Source | Coverage | Use |
|---|---|---|
| IMF PortWatch daily ports | 21 ports, 2,888 rows each | Container port calls |
| IMF PortWatch daily chokepoints | 10 chokepoints, 2,890 rows each | Container transits |
| IMF PortWatch disruptions | 132 natural-hazard events | Active-event features |
| IMF PortWatch port master | 2,071 ports | Provenance |
| Wikimedia Pageviews | 31 articles, 88,150 rows | Public-attention proxy |

The raw panel has **89,548 node-days**; the feature grid has **89,621** (31 nodes × 2,891 days). After the label eligibility rules, **81,881** rows are labelled.

The data is public and reproducible, but it is not a booking feed. Port calls are not TEU. Chokepoint transits are not corridor volume. Wikimedia pageviews are salience, not demand. The data card documents these limitations rather than hiding them.

**GDELT was evaluated but not used.** The DOC API returned persistent HTTP 429 from the build environment. Wikimedia pageviews provide a reproducible, key-free attention series; they are a salience proxy, not a demand signal. The ablation shows they add no out-of-time lift.

---

## 3. The label

A node-day is positive when:

```text
mean(value[t+1 ... t+7]) <= 0.80 * median(value[t-28 ... t-1])
and median(value[t-28 ... t-1]) >= 5
```

The label is about **persistence**, not a single bad day. A one-day dip is noise for an operations team; a week below 80% of normal is a reviewable event. The 7-day horizon matches a weekly review cadence. The minimum level of 5 keeps tiny ports from generating noise.

The last seven days of each node have no complete forward window and are **excluded**, not counted as negatives. This was a corrected bug in the build: the earlier version converted the unknown tail to zero, which inflated the negative class. The corrected pipeline excludes the tail and the results in this repository are the corrected ones.

The label is not a ground-truth disruption. A port can be disrupted without a 20% drop, and a drop can occur without a disruption. The event replay is the external stress test.

---

## 4. The method

### 4.1 Temporal split

| Split | Period | Labelled rows | Positives | Prevalence |
|---|---|---:|---:|---:|
| Train | 2019-01 to 2022-12 | 41,298 | 1,756 | 4.25% |
| Calibration | 2023 H1 | 5,287 | 167 | 3.16% |
| Policy | 2023 H2 | 5,448 | 346 | 6.35% |
| Test | 2024-01 to 2026-11 | 29,848 | 1,197 | 4.01% |

The split is temporal, not random. A random split would leak future information through overlapping windows and shared corridor conditions. The test set is never used for fitting, calibration, model selection, or cutoff selection.

### 4.2 Features

The 61 features fall into six groups:

- **Activity:** level, trend, ratios, robust z-scores, volatility, momentum, history.
- **Calendar:** Chinese New Year, Golden Week, year-end, seasonality.
- **Attention:** pageview level, z-score, spike, trend.
- **Events:** active hazards, recent starts, maximum alert rank.
- **Node / region:** chokepoint flag, region one-hots.
- **Graph / corridor:** betweenness, dependent ports, route risk, corridor stress, Cape/Suez/Bab ratios.

All features use information available at or before the node-day. The forward label is the only look-ahead variable.

### 4.3 Candidates

The candidate set is fixed:

1. L2 logistic regression, class-balanced, median imputation, standard scaling.
2. Histogram gradient boosting, unweighted.
3. Histogram gradient boosting, class-balanced.
4. Ablation: core activity + calendar + event + region, no graph or attention.
5. Ablation: full features minus attention.
6. Ablation: full features minus graph.
7. Rule baseline: rank by `-z_7`.

The champion is selected on **policy-half PR-AUC** among the three full candidates. Ablations and the rule are diagnostic. PR-AUC is primary because the positive rate is low and accuracy would be misleading.

### 4.4 Calibration and cutoff

Isotonic calibration is fit on 2023 H1. The cutoff is selected on 2023 H2 with a 50% precision target and a max-F1 fallback. The precision floor is unreachable, so the selected rule is **max-F1** at **0.1198**.

The cutoff sits on a discrete plateau. At 0.11 and 0.1198, the test queue is 397 episodes and $992.5K. At 0.12, it drops to 315 episodes and $787.5K. A small threshold change moves the review cost by about $200K. That sensitivity is a governance issue, not just a modelling issue.

### 4.5 Event replay

The event replay is a **separate model**, not the policy model applied to history. For each event, a class-balanced GBM is refit on data ending **30 days before the event start**, with a 120-day calibration window ending at the same cutoff. The cutoff is chosen on that pre-event window. This prevents any forward label from reaching the shock.

The events are:

- **Suez 2021:** a seven-day blockage.
- **Shanghai 2022:** a long lockdown.
- **Red Sea 2023:** a route diversion with Cape of Good Hope substitution.

---

## 5. The results

### 5.1 Model quality

| Metric | Test value |
|---|---:|
| PR-AUC | 0.093 |
| ROC-AUC | 0.727 |
| Brier | 0.0381 |
| ECE | 1.79% |
| Prevalence | 4.01% |
| Precision at 0.1198 | 11.2% |
| Recall at 0.1198 | 36.0% |
| F1 at 0.1198 | 0.171 |
| Alert rate | 12.9% |
| Alert-days | 3,843 |

The model is a **weak ranker**. PR-AUC 0.093 against a 4.01% base rate is better than random, but far from a strong classifier. ROC-AUC 0.727 is moderate. Calibration error is modest (ECE 1.79%), but the model under-predicts the level: mean predicted 3.40% versus 4.01% observed.

The policy window flatters the model: policy PR-AUC is **0.161**, test PR-AUC is **0.093**. The ranking weakens out of time. That is the central honest result.

### 5.2 Model comparison

| Candidate | Policy PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| **Logistic regression** | **0.1607** | **0.0930** | 0.7269 |
| Gradient boosting | 0.1204 | 0.0869 | 0.7329 |
| Gradient boosting (balanced) | 0.1193 | 0.0859 | 0.7248 |
| Ablation: no graph | 0.1490 | 0.1018 | 0.7509 |
| Ablation: no attention | 0.1463 | 0.0885 | 0.7294 |
| Ablation: core only | 0.1324 | 0.0885 | 0.7239 |
| Rule: `-z_7` | 0.1196 | — | — |

The champion wins on the policy half, but the no-graph ablation is the best test ranker (0.102 vs 0.093). This is a useful warning: a single split can pick a model that does not generalise best. The graph features help the GBM relative to core-only, but the full model does not beat the no-graph variant on test. The graph is useful for explanation and propagation, not proven incremental ranking.

Attention features add no out-of-time lift: removing them changes test PR-AUC from 0.093 to 0.089. They are kept as context, not as the edge.

### 5.3 Feature importance

Top permutation features on a 12,000-row test sample:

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

`ratio_7` is **not** the dominant feature. The model relies most on the level and persistence of activity, then on graph exposure. That is a more credible story than a single "anomaly ratio" feature, and it is consistent with the weak-but-real ranking signal.

### 5.4 Event replay

| Event | Node | Cutoff | First alert | Latency | Lead to trough | Max probability |
|---|---|---:|---|---:|---:|---:|
| Suez 2021 | Suez Canal | 0.500 | — | missed | — | 0.087 |
| Shanghai 2022 | Ningbo | 0.078 | 2022-03-29 | 1 d | 60 d | 0.167 |
| Shanghai 2022 | Shanghai | 0.078 | 2022-04-01 | 4 d | 28 d | 0.100 |
| Red Sea 2023 | Bab el-Mandeb | 0.150 | — | missed | — | 0.118 |
| Red Sea 2023 | Suez Canal | 0.150 | — | missed | — | 0.118 |

**What the replay says:**

- **Shanghai 2022 is detected.** Ningbo alerts one day after onset and 60 days before its trough; Shanghai alerts four days after onset and 28 days before its trough.
- **Suez 2021 is missed.** The blockage lasts seven days, the 7-day label barely registers it, and the event score peaks at 0.087, below the 0.500 event cutoff.
- **Red Sea 2023 is missed at the event cutoff.** The score peaks at 0.118, below 0.150.
- **The result is cutoff-sensitive.** At a common 0.11 cutoff applied retrospectively, the Red Sea alerts on 2023-12-21 (three days after onset) and 21 days before the Bab el-Mandeb trough. Shanghai's first alert moves to 2022-04-22 (25 days after onset), seven days before its trough. Suez is still missed.
- **Alerts follow onset, not the press release.** The median lead to event start is **−2.5 days** across the five event-node pairs. The value is the lead to the physical trough, not pre-event prediction.

The replay detects **1 of 3 events** at the corridor level and **2 of 5 event-node pairs**. That is the honest headline. A watchlist can still be useful after onset, but it is not a pre-event warning system.

### 5.5 Economics

| Assumption | Value |
|---|---:|
| Annual freight exposure | $500M |
| Reroutable share | 10% |
| Loss rate | 35% |
| Review cost | $2,500 / episode |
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

## 6. What did not work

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

These are documented in the model card, data card, and business case rather than buried in a notebook.

---

## 7. What the project demonstrates

| Area | Evidence |
|---|---|
| **AI / machine learning** | Logistic and gradient-boosted candidates, isotonic calibration, permutation importance, ablations, temporal validation |
| **Data science** | 89,621-node-day panel, forward label design, leakage controls, PR-AUC/ROC/Brier/ECE, threshold frontier |
| **IT / engineering** | Typed Python package, 22 tests, Ruff, CI, Dockerfile, Streamlit, deterministic report generation |
| **Economics** | Review-cost model, protected-value model, break-even, threshold economics, explicit assumptions |
| **Business / consulting** | Executive memo, event replay, pilot design, measured-vs-modelled boundary, negative-result communication |
| **China / global supply chains** | China–EU container corridor, 21 ports, 10 chokepoints, Suez/Shanghai/Red Sea case studies |

The most transferable skill is not the model. It is the discipline of taking a plausible idea, building the pipeline, testing it honestly, and reporting that it does not work as hoped. That is what a serious analyst does before asking for a pilot budget.

---

## 8. What would change the decision

1. **A booking-level pilot.** Link alerts to shipments, transit times, expedite costs, and stockouts. Without this, the value model is a hypothesis.
2. **AIS and port-queue data.** Improve timeliness and distinguish a demand drop from congestion.
3. **A label sensitivity study.** Test 15% / 7-day and 20% / 14-day labels, plus event-specific labels.
4. **A null-event set.** Measure how often the model alerts before non-events.
5. **A triage layer.** Severity, node criticality, customer exposure, and duplicate suppression.
6. **A pre-registered pilot with a kill criterion.** Define success before the pilot starts.

The immediate next experiment is **external validation**, not another public proxy.

---

## 9. Reproduce

```powershell
$env:PYTHONPATH='src'
python scripts/download_data.py --config configs/base.yaml
python scripts/build_features.py --config configs/base.yaml
python scripts/train_model.py --config configs/base.yaml
python scripts/run_backtest.py --config configs/base.yaml
python -m chainsignal.reporting --config configs/base.yaml
python -m streamlit run src/chainsignal/app.py
```

The pipeline writes the metrics, predictions, figures, and a five-page executive PDF. The app reads committed artefacts; it does not retrain in the browser.

---

## 10. Conclusion

ChainSignal is a complete public-data corridor-monitoring stack: ingestion, 61 features, temporal validation, calibration, a threshold frontier, a prequential event replay, a review-cost model, a Streamlit cockpit, and an executive PDF.

Its most useful result is not the PR-AUC. It is the demonstration that **a plausible signal can be real, weak, late, and expensive at the same time**. The model ranks future stress better than random, detects a long lockdown, misses a short blockage and a route diversion at its policy cutoff, and costs more to review than the one event it protects.

That is a decision-ready finding. It says: do not deploy this standalone; run a narrow pilot with better data and a kill criterion. The repository makes that recommendation defensible because every number is reproducible and every failure is documented.

---

*Prepared as a portfolio case study for Tsinghua University's IMIS program. The data is public; the economics are illustrative; the reasoning is the deliverable.*
