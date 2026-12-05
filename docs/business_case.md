# Business Case: ChainSignal

**A feasibility study, not a savings claim.**

---

## 1. Executive summary

A China–EU container booking crosses a sequence of ports and chokepoints. An operations team sees its own bookings, not the whole corridor. A blockage at Suez, a lockdown at Shanghai, or a Red Sea diversion changes transit time and cost before it shows up in quarterly financials.

ChainSignal asks a narrow question: **can public port-call and chokepoint-transit data produce a calibrated stress signal that is cheap enough to review?** The answer from this build is:

- **Yes, weakly.** The model ranks future stress node-days better than random (test PR-AUC 0.093 against a 4.01% base rate), but it is not a strong classifier.
- **Sometimes, late.** The event replay detects Shanghai 2022 but misses Suez 2021 and the Red Sea 2023 at the event-specific cutoffs. The median lead to event start is negative; the value is the lead to the physical trough, not pre-event prediction.
- **Not yet, economically.** At the selected 0.1198 cutoff, the test queue produces 397 review episodes and $992.5K of review, against $671K of protected value from the one detected event. The program net is **−$321K** under illustrative assumptions.

The recommendation is **not** to deploy a standalone early-warning product. It is to run a narrow shadow-mode pilot with a forwarder or carrier, using booking-level outcomes, AIS, and port-queue data, and to treat the current model as a watchlist generator that requires human triage.

---

## 2. User and decision

### 2.1 Primary user

A corridor operations or control-tower team at a carrier, forwarder, 3PL, or large importer/exporter. The team already monitors bookings, vessel schedules, and customer service levels. It does not have a cross-node public-data view of physical activity.

### 2.2 Decision

The model supports one decision:

> **Which node-day should an analyst review, and is the review worth $2,500?**

It does **not** support automated rerouting, booking changes, inventory purchases, or customer commitments. Those decisions need booking-level context and human judgment.

### 2.3 Current workaround

- Carrier notices and schedule updates.
- Port authority announcements.
- News and social media.
- Excel trackers and manual checks.
- Customer service escalations after a delay is already visible.

The gap is not information; it is **triage**. A team can find a disruption after it is news. The harder problem is deciding which of many signals deserves a review before the next planning cycle.

---

## 3. Value proposition

| Lever | What changes | Evidence in this build |
|---|---|---|
| Earlier physical signal | See a persistent drop in port calls or transits before it reaches financials | Test PR-AUC 0.093; Shanghai alerts 1–4 days after onset and 28–60 days before the trough |
| Cross-node view | See upstream and downstream exposure, not just one port | 31-node graph; `dependent_ports`, `node_betweenness`, `route_risk_*` |
| Review triage | Collapse alert-days into episodes | 3,843 alert-days → 397 episodes at 0.1198 |
| Explicit cost | Price the queue, not just the model | $2,500 per episode; $992.5K test review |
| Event replay | Test the signal against known shocks | 1 of 3 events detected at event-specific cutoffs |
| Honest failure | Avoid a false savings claim | Program net −$321K at 0.1198 |

The strongest value is **triage and cross-node context**, not prediction accuracy. A watchlist that helps an analyst ask the right question can be useful even when its PR-AUC is modest. A watchlist that fires 3,843 times and costs $992K is not useful without a triage layer.

---

## 4. Cost model

| Assumption | Value | Why |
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
daily_exposure = $500M / 365
protected_value = daily_exposure × 10% × 35% × protected_days
```

At 14 protected days, the maximum protected value per event is **$671,233**. That is the Shanghai 2022 result: 14 protected days, $671,233 protected, $32,500 review (13 episodes), net $638,733.

The test queue at 0.1198 costs **$992,500** (397 episodes). Charging all of it against the one detected event gives **−$321,267**.

These numbers are illustrative. They are not audited savings, and they are not a forecast. The purpose is to make the tradeoff explicit: a queue that costs $1M to review must protect more than $1M of value to be self-funding.

---

## 5. Results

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
| Alert-days | 3,843 |
| Episodes | 397 |
| Episode precision | 21.9% |
| Review cost | $992,500 |

The model is a weak ranker. It is better than random and better than the rule baseline on the policy half, but the margin is not large enough to justify automated action. Calibration is modest; the model under-predicts the level (mean predicted 3.40% vs observed 4.01%).

### 5.2 Threshold frontier

| Cutoff | Alert-days | Episodes | Episode precision | Recall | Review cost |
|---:|---:|---:|---:|---:|---:|
| 0.050 | 4,515 | 445 | 19.3% | 39.2% | $1,112,500 |
| 0.110 | 3,843 | 397 | 21.9% | 36.0% | $992,500 |
| **0.1198** | **3,843** | **397** | **21.9%** | **36.0%** | **$992,500** |
| 0.125 | 2,428 | 315 | 25.7% | 24.4% | $787,500 |
| 0.200 | 656 | 124 | 29.0% | 7.5% | $310,000 |
| 0.300 | 202 | 54 | 25.9% | 3.8% | $135,000 |

The frontier is not smooth. The selected cutoff sits on a discrete plateau: 0.11 and 0.1198 produce the same queue, while 0.12 drops to 315 episodes. A small threshold change can move the review cost by $200K. That is a governance issue, not just a modelling issue.

### 5.3 Event replay

| Event | Detected? | First alert | Lead to trough | Max probability |
|---|---|---|---:|---:|
| Suez 2021 | No | — | — | 0.087 |
| Shanghai 2022 (Ningbo) | Yes | 2022-03-29 | 60 d | 0.167 |
| Shanghai 2022 (Shanghai) | Yes | 2022-04-01 | 28 d | 0.100 |
| Red Sea 2023 (Bab el-Mandeb) | No | — | — | 0.118 |
| Red Sea 2023 (Suez) | No | — | — | 0.118 |

At a common 0.11 cutoff applied retrospectively, the Red Sea alerts on 2023-12-21 (three days after onset) and 21 days before the Bab el-Mandeb trough. Shanghai's lead shrinks to seven days. Suez is still missed.

The event replay is the strongest argument for a pilot and the strongest argument against a product claim. It shows the signal can work on a long, physical event. It also shows the signal misses a short blockage and a route diversion at the policy cutoff.

---

## 6. What would make this a business

A viable product needs four things this build does not have:

1. **Booking-level outcomes.** Link alerts to shipments, transit times, expedite costs, and stockouts. Without this, the value model is a hypothesis.
2. **A triage layer.** A queue of 397 episodes per test period is too large for a small team. Add severity, node criticality, customer exposure, and duplicate suppression.
3. **Better data.** AIS vessel tracks, port queues, carrier schedules, and customs or terminal data would improve timeliness and reduce false positives.
4. **A pilot with a kill criterion.** Define in advance what would count as success: e.g., 20% reduction in review time per detected event, or 10% fewer expedites, with a pre-registered measurement plan.

The current build is a **feasibility study** that de-risks the data pipeline, the label, the evaluation, and the economics. It is not a product.

---

## 7. Pilot design

### 7.1 Scope

- **Duration:** 8–12 weeks.
- **Corridor:** one China–EU service string, not the full 31-node graph.
- **Nodes:** 2–3 origin ports, 1–2 chokepoints, 1–2 destination ports.
- **Users:** 2–4 operations analysts and one control-tower lead.
- **Mode:** shadow mode. Alerts are logged and reviewed; they do not change bookings.

### 7.2 Data

| Data | Purpose | Access |
|---|---|---|
| Booking-level shipments | Link alerts to outcomes | Forwarder/carrier partner |
| AIS vessel tracks | Improve timeliness and route detection | Commercial or public AIS |
| Port queues and berth waits | Distinguish demand drop from congestion | Port authority or vendor |
| Carrier schedules | Separate schedule changes from disruption | Partner |
| Expedite and stockout costs | Replace illustrative economics | Finance partner |

### 7.3 Success metrics

| Metric | Target | Why |
|---|---|---|
| Alert precision (episode) | ≥ 25% | A queue that is mostly noise will be ignored |
| Lead to trough | ≥ 14 days median | Enough time to review and act |
| Analyst review time | ≤ 30 min per episode | The $2,500 assumption must be tested |
| Detected events | ≥ 2 of 3 pre-registered events | A single event is anecdotal |
| False-alert cost | ≤ protected value | The program must be self-funding or explicitly subsidised |
| User trust | ≥ 3/5 median | A watchlist that analysts do not trust will not be used |

### 7.4 Kill criteria

Stop or redesign the pilot if:

- Episode precision stays below 15% after the first 6 weeks.
- The median lead to trough is below 7 days.
- Analysts spend more than 60 minutes per episode.
- The queue is dominated by one node or one data artefact.
- The partner cannot provide booking-level outcomes.

A kill criterion is a feature, not a failure. It prevents a weak signal from becoming an expensive programme.

---

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| False positives | Alert fatigue; wasted analyst time | Episode de-duplication, severity tiers, human triage |
| Missed short events | False sense of coverage | Add AIS and port-queue data; use event-specific labels |
| Data latency | Alerts arrive after the trough | Measure update lag; set a freshness SLA |
| Port calls ≠ TEU | Weak link to financial value | Validate against booking-level outcomes |
| Stylised corridor | Results do not transfer to a real service | Replace with partner's actual service string |
| Label choice | Results are an artefact of 20% / 7 days | Run 15% / 7-day and 20% / 14-day sensitivity |
| Model drift | Precision falls over time | Monitor PSI, calibration, alert rate, episode precision |
| Public-source terms | Legal or compliance issue | Review IMF and Wikimedia terms before redistribution |
| Overclaiming | Reputational risk | Keep the negative result in every summary |

---

## 9. Build vs buy

| Option | Pros | Cons | Fit |
|---|---|---|---|
| Build in-house | Control, custom corridor, no licence fee | Data engineering, model risk, maintenance | Good for a carrier/forwarder with a data team |
| Buy a supply-chain risk platform | Faster, broader data, support | Expensive, generic, opaque | Good for a small team with a urgent need |
| Partner with a data vendor | AIS, port queues, schedules | Integration and contract complexity | Best for a pilot |
| Use public data only | Cheap, reproducible, transparent | Weak signal, no booking link | Good for a feasibility study, not a product |

The honest recommendation is **partner for data, build the triage layer**. The public-data model is not a moat. The moat, if any, is the integration with bookings, the workflow, and the outcome data.

---

## 10. Recommendation

1. **Do not deploy the current model as a standalone early-warning system.** The evidence does not support it.
2. **Use it as a watchlist and research artefact.** The pipeline, label, event replay, and cost model are reusable.
3. **Run a narrow shadow-mode pilot** with a forwarder or carrier that can provide booking-level outcomes.
4. **Invest in data before modelling.** AIS, port queues, and carrier schedules are more likely to improve the signal than another model class.
5. **Keep the negative result visible.** The program net is −$321K at the selected cutoff. That is the most important number in the business case.

---

## 11. Assumption register

| Assumption | Value | Source | Sensitivity |
|---|---:|---|---|
| Annual freight exposure | $500M | Illustrative | Linear in protected value |
| Reroutable share | 10% | Illustrative | Linear |
| Expedite premium | 15% | Illustrative | Linear |
| Stockout margin loss | 20% | Illustrative | Linear |
| Loss rate | 35% | 15% + 20% | Linear |
| Review cost | $2,500 / episode | Illustrative | Linear in review cost |
| Minimum lead | 5 days | Illustrative | Step function |
| Maximum protected days | 14 | Illustrative | Linear up to 14 |
| Event set | 3 events | Hand-specified | Small sample |
| Corridor | 31 nodes | Stylised | External validity risk |

If finance disagrees with any assumption, recompute the frontier rather than arguing about the headline. The model's ranking and the review cost are separate from the value assumptions.

---

*This business case is part of a portfolio feasibility study. It is not investment advice, an audited savings estimate, or a commitment to a product roadmap.*
