# ADR-0001: Use Public PortWatch Data and a Stylised Corridor

- **Status:** Accepted
- **Date:** 2026-12-05
- **Deciders:** ChainSignal Project

---

## Context

The portfolio needs a project on global supply chains with a China angle. The ideal data would be booking-level shipment records, carrier schedules, port queues, and customs data. That data is proprietary, expensive, or restricted. A portfolio project cannot depend on a data partnership that does not exist yet.

The available public options were:

1. **IMF PortWatch** daily port calls and chokepoint transits, derived from AIS.
2. **GDELT** news and event data.
3. **UN Comtrade** monthly trade values.
4. **World Bank LPI** and other annual indices.
5. **Company earnings calls** and news.

PortWatch was the best fit for a daily, physical, cross-node signal. It is public, key-free, reproducible, and covers both ports and chokepoints. It is also a proxy: port calls are not TEU, and chokepoint transits are not corridor volume.

GDELT was evaluated but returned persistent HTTP 429 from the build environment. UN Comtrade is monthly and too coarse for a 7-day label. The LPI is annual. Earnings calls are unstructured and not a daily signal.

---

## Decision

Use **IMF PortWatch** as the primary physical-activity source:

- `Daily_Ports_Data` for 21 ports.
- `Daily_Chokepoints_Data` for 10 chokepoints.
- `portwatch_disruptions_database` for natural-hazard event features.
- `PortWatch_ports_database` for the port master.

Use **Wikimedia Pageviews** as a public-attention proxy after GDELT was unavailable.

Define a **stylised China–EU container corridor** of 31 nodes. Encode route dependencies as the chokepoints a shipment from each port must transit to reach Europe. Use the graph for exposure features, not for routing optimisation.

Do **not** claim a China pilot, carrier partnership, or booking-level validation. Document the transferability gap explicitly.

---

## Consequences

### Positive

- Reproducible with no API key or paid data.
- Daily frequency supports a 7-day forward label.
- Covers both ports and chokepoints, enabling cross-node features.
- The data card and manifest make provenance auditable.
- The project can be run on a laptop in minutes.

### Negative

- Port calls are not TEU, value, or bookings.
- Chokepoint transits include all traffic, not only China–EU cargo.
- The corridor is stylised; a real carrier's service string will differ.
- PortWatch may revise history; the raw snapshot is dated.
- There is no booking-level outcome to validate the economics.
- The signal is weak and the program net is negative.

### Neutral

- The project is a feasibility study, not a product.
- The event replay is descriptive, not causal.
- A pilot with a forwarder or carrier is the next step.

---

## Alternatives considered

| Alternative | Why not |
|---|---|
| Proprietary AIS or port-queue data | Cost and access; not available for a portfolio build |
| Customs or bill-of-lading data | Restricted, expensive, and often not daily |
| UN Comtrade | Monthly; too coarse for a 7-day label |
| GDELT | Persistent HTTP 429 from the build environment |
| World Bank LPI | Annual; not a daily signal |
| Earnings-call NLP | Unstructured; not a physical-activity series |
| A single-port case study | Too narrow for a corridor and cross-node story |

---

## Follow-up

1. Run a label sensitivity study (15% / 7-day, 20% / 14-day).
2. Add a null-event set to measure false positives.
3. Pilot with a forwarder or carrier that can provide booking-level outcomes.
4. Add AIS vessel tracks and port queues if the pilot justifies the data cost.
5. Replace the stylised corridor with the partner's actual service string.

---

*This ADR is part of a portfolio feasibility study. It records a design choice, not a claim that the data is sufficient for production.*
