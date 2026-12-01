# Contributing to Stock AI Predictor

## Current contribution boundary

The repository's README previously said MIT, but the reviewed default branch has no root `LICENSE` file. Until the owner selects and publishes a licence and contributor terms, use issues for review, questions and reproducible bug reports only. Do not submit code, documentation, datasets, model weights, charts or other material intended for redistribution.

## Research review priorities

Independent review is especially valuable for:
- Data provenance, provider terms, point-in-time availability and survivorship bias.
- Leakage-free chronological splits and reproducible feature construction.
- Baselines (including naive and simple statistical baselines), uncertainty and calibration.
- Backtesting with realistic commissions, slippage, liquidity constraints and transaction timing.
- Out-of-sample validation, regime changes, drawdown and failure analysis.
- Reproducible model artifacts, environment capture and benchmark commands.

A high accuracy number on a single dataset is not sufficient evidence of predictive usefulness. Do not present generated forecasts as guaranteed outcomes or personalized investment advice.

## AI contribution disclosure

Disclose any AI tools/models used, which files or sections were assisted, what a human reviewed, and which tests/experiments were independently rerun. Contributors remain responsible for data rights, statistical validity, security and factual claims. Do not submit bulk-generated material without substantive human review or fabricate benchmark evidence.

## Validation

Before accepting code contributions, the owner must publish the licence/contributor terms, repair CI on the default branch and define a reproducible research protocol. Run the exact tests and report data version, seeds, split dates, dependency versions and baseline comparisons. Never commit provider credentials, API keys or private market-data exports.
