# experimentation-lab

Decision science on real public data: **A/B testing, uplift targeting, forecasting and causal inference**, each written up the way a stakeholder would read it, plus a casebook of the analytical mistakes each method guards against.

| Case | Data | Question | Methods |
| --- | --- | --- | --- |
| [1. Incrementality test](reports/abtest.md) | Criteo uplift: ~14M users from a real randomised advertising test (85% treated) | Did the campaign raise visits and conversions, by how much, and whom should it target? | Sample-ratio check, two-proportion tests with absolute and relative CIs, power and sample size, CUPED/CUPAC variance reduction, T-learner uplift with Qini evaluation |
| [2. Demand forecast](reports/forecast.md) | NYC TLC yellow-taxi trips, 2023–2026 (monthly Parquet) | How many trips tomorrow and next week? | Seasonal naive, Holt-Winters, gradient boosting on lags; rolling-origin backtest; MAE/RMSE/MAPE/MASE; empirical 80% intervals with coverage check |
| [3. Policy effect](reports/causal.md) | Same trips; the Manhattan congestion charge started 5 Jan 2025 | What did the charge do to pickups inside the zone? | Difference-in-differences on the daily log gap, Newey-West errors, pre-trend test, placebo dates, event study |
| [Review casebook](review/README.md) | Numbers from the three cases | What would a careless analysis have concluded? | Peeking, wrong SRM baseline, relative-lift spin, leaky forecast validation, no naive baseline, before/after attribution, autocorrelated errors, "A/B test" misuse |

**Results:** _run me_ (see "Run it"; tables are written to `reports/` from the real data).

## Design choices

- **SQL first.** Raw files are queried in place with DuckDB (`sql/*.sql`): 14M rows aggregate in seconds with no database server and no full copy in memory.
- **The zone is found in the data, not typed in.** Case 3 defines the congestion zone as the pickup zones where most 2025 trips carry the congestion fee field, so there is no hand-maintained list to get wrong.
- **Every model is compared with a naive baseline**, and every interval is checked: forecast intervals are built from earlier errors only and scored on later days.
- **Readouts follow the order a reviewer checks:** is the split right, what is the effect with uncertainty, was the test big enough, could it have been more sensitive, and who drives it.
- **Statistical code is tested against known answers** (`tests/`): planted effects are recovered, A/A simulations hold their error rate, sample sizes reach the planned power.

## Run it

```bash
pip install -e . datasets pytest
python scripts/download_criteo.py                                # Hugging Face: criteo/criteo-uplift -> data/criteo-uplift.parquet
python scripts/download_tlc.py --start 2023-01 --end 2026-10     # nyc.gov TLC trip records -> data/tlc/
python scripts/run_abtest.py   --data data/criteo-uplift.parquet
python scripts/run_forecast.py --trips "data/tlc/yellow_tripdata_*.parquet" --zones data/tlc/taxi_zone_lookup.csv
python scripts/run_causal.py   --trips "data/tlc/yellow_tripdata_*.parquet" --zones data/tlc/taxi_zone_lookup.csv
python scripts/run_review.py
pytest -q
```

Data stays out of git (`.gitignore`). Criteo uplift is CC BY-NC-SA 4.0 (Diemert et al., 2018); TLC trip records are published by the NYC Taxi & Limousine Commission.

## Layout

```
sql/            DuckDB queries over the raw files
src/explab/     abtest.py, uplift.py, forecast.py, causal.py, data.py
scripts/        download_*, run_abtest, run_forecast, run_causal, run_review
reports/        generated readouts (markdown + json)
review/         generated casebook of analytical mistakes
tests/          methods checked against known answers
```
