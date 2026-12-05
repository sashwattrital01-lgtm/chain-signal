# ADR-0002: Use a 7-Day Forward Drop Label

- **Status:** Accepted
- **Date:** 2026-12-05
- **Deciders:** ChainSignal Project

---

## Context

The model needs a target that represents an operationally meaningful stress event, not a one-day anomaly. The label must be:

- **Forward-looking:** known only after the node-day, so the model is genuinely predictive.
- **Persistent:** a single bad day is noise for an operations team.
- **Frequent enough:** the positive class must be learnable on 41,298 training rows.
- **Interpretable:** an analyst should be able to explain why a node-day is positive.

The alternatives were:

1. **Same-day anomaly:** flag a day below a rolling threshold. This is not forward-looking; it cannot support an early-warning claim.
2. **30% forward drop:** too rare in the pilot data; too few positives to train and evaluate.
3. **14- or 21-day forward horizon:** fewer positives and a blurred event timing.
4. **Volatility spike:** less interpretable for an operations team and not necessarily a disruption.
5. **Event labels from a hand-specified catalog:** too few events and not available for every node-day.

A 20% drop over a 7-day forward window was the best tradeoff in the pilot.

---

## Decision

A node-day `t` is positive when:

```text
mean(value[t+1 ... t+7]) <= 0.80 * median(value[t-28 ... t-1])
and median(value[t-28 ... t-1]) >= 5
```

Implementation details:

- Baseline: trailing 28-day median, shifted one day.
- Forward: 7-day mean, shifted seven days.
- Minimum level: 5 daily calls or transits.
- Tail: the last seven days of each node are `NaN`, not zero.
- Split: temporal; train 2019–2022, calibrate 2023 H1, select cutoff 2023 H2, test 2024–2026.

The label is a proxy for operational stress, not a ground-truth disruption. The event replay is a separate stress test.

---

## Consequences

### Positive

- The label is genuinely forward-looking and cannot be computed from the current day alone.
- It captures persistent drops, which are more actionable than one-day dips.
- It is simple enough to explain to an operations audience.
- It produces enough positives for a stable temporal evaluation (1,756 train, 1,197 test).
- It is reproducible from the public data.

### Negative

- It misses short blockages: Suez 2021 lasts seven days and barely registers.
- It may over-count persistent low-activity periods that are not disruptions.
- It is sensitive to the 20% threshold; 30% was too rare, 15% may be too noisy.
- Overlapping forward windows mean node-days are not independent; metrics are descriptive.
- It is not an event label; a port can be disrupted without a 20% drop.

### Neutral

- The label is a design choice, not a universal definition of supply-chain stress.
- A production study should test multiple labels and pre-register the choice.

---

## Alternatives considered

| Alternative | Why not |
|---|---|
| Same-day anomaly | Not forward-looking; cannot support early warning |
| 30% forward drop | Too rare; too few positives |
| 14-day forward horizon | Fewer positives; blurred event timing |
| 21-day forward horizon | Even fewer positives; too slow for a weekly review |
| Volatility spike | Less interpretable; not necessarily a disruption |
| Hand-labelled events | Too few events; not available for every node-day |
| Change in trend only | Ignores the level; a low but stable port is not a new stress event |

---

## Follow-up

1. Run 15% / 7-day and 20% / 14-day sensitivity.
2. Add event-specific labels for the replayed events.
3. Test a two-stage label: persistent drop plus a minimum severity.
4. Compare with a volatility-based label as a robustness check.
5. Pre-register the label choice before a pilot.

---

*This ADR is part of a portfolio feasibility study. It records a design choice and its known failure modes.*
