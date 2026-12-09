# Changelog

All notable changes to ChainSignal are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- Rebuilt the Streamlit cockpit with seven views, shared historical controls,
  a local corridor basemap, and shareable node profiles.
- Added searchable alert episodes, session review marks, and filtered CSV
  exports for triage, historical scores, and policy comparisons.
- Added a policy lab that recomputes held-out alert load and review costs at
  the selected cutoff and compares them with the published policy.
- Updated the weekly alert trend when the cutoff changes, distinguished
  missing scores on the map, and packaged dashboard configuration in Docker.

## [0.1.0] - 2026-12-04

### Added

- Public-data ingestion for IMF PortWatch daily port calls, chokepoint transits,
  the disruption database, and the port metadata table, with checksums and a
  download manifest.
- Wikimedia pageviews ingestion for 31 corridor articles as a public-attention
  proxy.
- A 31-node stylised China-EU container corridor (21 ports, 10 chokepoints) with
  route dependencies, coordinates, and graph features.
- A 61-feature node-day matrix covering activity ratios, calendar effects,
  active hazards, graph exposure, and attention.
- A 20% forward-drop label over a 7-day horizon with a minimum activity level,
  plus train/calibration/policy/test temporal splits.
- Logistic, histogram gradient boosting, balanced gradient boosting, three
  ablations, and a rule baseline with isotonic calibration and champion
  selection.
- Prequential event replay for Suez 2021, Shanghai 2022, and the Red Sea 2023
  diversion, with data ending 30 days before each event.
- Alert-episode de-duplication, a threshold frontier, and an explicit,
  illustrative review-cost and protected-value model.
- A five-view Streamlit cockpit, six report figures, and a five-page executive
  PDF.
- Tests, Ruff configuration, CI, Dockerfile, Makefile, and PowerShell runner.

### Notes

- PortWatch is a physical-activity proxy, not TEU or booking data.
- GDELT was evaluated but returned persistent HTTP 429 from the build
  environment, so it is not used in verified results.
- The economics are illustrative assumptions, not audited savings.
