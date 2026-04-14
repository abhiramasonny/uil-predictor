# UIL prediction

## Setup

Build the Rust scraper binary:

```bash
cargo build --release
```

Optional Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

The Python tools in `uil_tools/` use the standard library only.

## Quick Start

Run from repo root.

1. Collect raw data:

```bash
python -m uil_tools collect --start-year 2004 --end-year 2026 --levels district region state
```

2. Merge into processed CSVs:

```bash
python -m uil_tools merge
```

3. Run 2026 regional predictions:

```bash
python -m uil_tools predict --year 2026 --sims 10000 --top-n 10
```

4. Serve dashboard:

```bash
python -m uil_tools serve --open
```

By default loads `data/processed/regional_predictions_2026.json`.

## Python Toolbox Commands

Run one command:

```bash
python -m uil_tools <command> [options]
```

Available commands:

- `collect`: scrape data into `data/raw/<subject>/<level>/<year>.json`.
- `merge`: merge all raw JSON into:
  - `data/processed/individuals.csv`
  - `data/processed/teams.csv`
  - `data/processed/summary.json`
- `predict`: Monte Carlo regional predictions for a target year.
  - Outputs:
    - `data/processed/regional_predictions_<year>.json`
    - `data/processed/regional_predictions_<year>_individuals.csv`
    - `data/processed/regional_predictions_<year>_teams.csv`
    - `data/processed/regional_predictions_<year>_winners.csv`
- `predict-any`: generalized historical predictor for region/state with filters and qualifier strategy.
- `backvalidate`: historical backtesting and metrics.
  - Outputs:
    - `data/processed/regional_backtest_summary.json`
    - `data/processed/regional_backtest_yearly.csv`
    - `data/processed/regional_backtest_events.csv`
- `tune`: random-search weight tuning against historical outcomes.
  - Outputs:
    - `data/processed/optimized_weights.json`
    - `data/processed/weight_tuning_results.json`
- `serve`: local HTTP server for the dashboard.

## Example Workflows

### Full Data Refresh

```bash
cargo build --release
python -m uil_tools collect --start-year 2004 --end-year 2026 --levels district region state
python -m uil_tools merge
python -m uil_tools predict --year 2026 --sims 10000 --weights-file data/processed/optimized_weights.json
python -m uil_tools serve --open
```

### Backtest and Tune

```bash
python -m uil_tools backvalidate --start-year 2016 --end-year 2024 --sims 400
python -m uil_tools tune --trials 200 --start-year 2016 --end-year 2024
python -m uil_tools predict --year 2026 --weights-file data/processed/optimized_weights.json
```

### Historical Scenario Prediction (Region or State)

```bash
python -m uil_tools predict-any \
  --target-level region \
  --year 2022 \
  --event-type both \
  --subject Mathematics \
  --conference 5 \
  --region 2 \
  --qualifier-mode auto \
  --sims 5000
```