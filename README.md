# experimentation-lab

Decision science on real public data: **A/B testing, uplift targeting, forecasting and causal inference**, each written up the way a stakeholder would read it, plus a casebook of the analytical mistakes each method guards against.

| Case | Data | Question | Methods |
| --- | --- | --- | --- |
| [1. Incrementality test](reports/abtest.md) | Criteo uplift: ~14M users from a real randomised advertising test (85% treated) | Did the campaign raise visits and conversions, by how much, and whom should it target? | Sample-ratio check, two-proportion tests with absolute and relative CIs, power and sample size, CUPED/CUPAC variance reduction, T-learner uplift with Qini evaluation |
| [2. Demand forecast](reports/forecast.md) | NYC TLC yellow-taxi trips, 2023–2026 (monthly Parquet) | How many trips tomorrow and next week? | Seasonal naive, Holt-Winters, gradient boosting on lags; rolling-origin backtest; MAE/RMSE/MAPE/MASE; empirical 80% intervals with coverage check |
| [3. Policy effect](reports/causal.md) | Same trips; the Manhattan congestion charge started 5 Jan 2025 | What did the charge do to pickups inside the zone? | Difference-in-differences on the daily log gap, Newey-West errors, pre-trend test, placebo dates, event study |
| [Review casebook](review/README.md) | Numbers from the three cases | What would a careless analysis have concluded? | Peeking, wrong SRM baseline, relative-lift spin, leaky forecast validation, no naive baseline, before/after attribution, autocorrelated errors, "A/B test" misuse |

## Results (real data, December 2026)

**1. Incrementality test (13,979,592 users).** The 85/15 split matches the design (p = 0.999). Treatment raised visits by **+1.03 percentage points (+27%, 95% CI +26% to +28%)** and conversions by **+0.115 pp on a 0.194% base (+59%, CI +54% to +65%)**. Targeting the top 30% of users by predicted uplift captures **81% of the incremental visits** (Qini 0.305); the model ranks well at the top but is miscalibrated in the bottom decile. **Finding:** variance reduction (CUPAC) moved the visit estimate from +1.10 to +0.68 pp on a 2M-user sample, which a valid adjustment never does. The arms pass the usual "SMD < 0.1" balance rule, but at this size the largest difference (0.05) is about 25x what chance allows. Which estimate is right depends on when the features were recorded, so the report gives the range and the question to ask.

**2. Demand forecast (Jan 2023 to Oct 2026, 1,400 days).** Gradient boosting on lagged demand: **MAPE 6.8%, 26% lower error than "same day last week"** (MASE 0.71); exponential smoothing 8.4%. It over-forecasts by about 3,500 trips/day (+3%), and its 80% intervals covered 75% of days, so it needs recalibration before use. A shuffled cross-validation would have reported MAE 6,106 instead of the honest 8,178: **25% too optimistic.**

**3. Congestion charge (5 Jan 2025).** A plain difference-in-differences said **-4.1%** but **failed its placebo tests**: the downtown-vs-uptown gap is seasonal (about +11% every summer). Redesigned as a year-over-year DiD validated on a placebo year (2024 vs 2023), it shows a **pre-existing -2.4% trend** and a policy effect of **-1.8% (95% CI -3.7% to +0.2%)**: no clear effect on yellow-taxi pickups inside the zone. Naive alternatives gave +3.1% (before/after) and +15.3% (year over year). Main threat: spillover, since trips into the zone from the comparison area also pay.

**What the three cases share:** every first answer was checked, and in two of three the checks changed the conclusion.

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
