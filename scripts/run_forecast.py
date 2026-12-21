"""Case 2: forecasting daily NYC yellow-taxi demand, 7 days ahead, with a rolling-origin backtest.

    python scripts/run_forecast.py --trips "data/tlc/yellow_tripdata_*.parquet" --zones data/tlc/taxi_zone_lookup.csv
Writes reports/forecast.md and reports/forecast.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from explab import forecast
from explab.data import tlc_daily


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trips", required=True)
    p.add_argument("--zones", required=True)
    p.add_argument("--origins", type=int, default=26)
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)

    daily = tlc_daily(a.trips, a.zones)
    y, cleaning = forecast.clean_daily(daily.groupby("day")["trips"].sum())
    bt = forecast.backtest(y, n_origins=a.origins)
    summary = forecast.summarise_backtest(bt, y)
    cov = forecast.interval_coverage(bt)
    leak = forecast.random_split_mae(y)
    honest_gbm = float(summary.loc[summary.model == "gbm", "MAE"].iloc[0])
    out = {"days": len(y), "start": str(y.index.min().date()), "end": str(y.index.max().date()),
           "mean_daily_trips": float(y.mean()), "cleaning": cleaning, "backtest": summary.to_dict("records"),
           "interval_80": cov, "random_split_mae": leak, "rolling_origin_gbm_mae": honest_gbm}
    (a.out / "forecast.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    bt.to_csv(a.out / "forecast_backtest.csv", index=False)

    L = ["# Case 2: 7-day forecast of daily NYC yellow-taxi trips", "",
         f"Data: {out['start']} to {out['end']} ({len(y)} days, mean {y.mean():,.0f} trips/day; {cleaning['dropped_days']} incomplete days "
         "excluded, e.g. months whose file was missing). "
         f"Rolling-origin backtest: {bt.origin.nunique()} weekly origins, each forecasting the next 7 days from data before it.", "",
         "| Model | MAE | RMSE | MAPE | sMAPE | MASE | Bias |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in summary.to_dict("records"):
        L.append(f"| {r['model']} | {r['MAE']:,.0f} | {r['RMSE']:,.0f} | {r['MAPE_%']:.1f}% | {r['sMAPE_%']:.1f}% | {r['MASE']:.2f} | {r['bias']:+,.0f} |")
    L += ["", f"80% prediction intervals (from earlier errors only): actual coverage {cov['coverage'] * 100:.0f}% over {cov['n']} days, mean width ±{cov['mean_width_pct'] / 2:.1f}%.",
          "", f"For comparison, a shuffled 5-fold split with a 1-day lag (the leaky way) reports MAE {leak:,.0f} vs {honest_gbm:,.0f} for the honest 7-day-ahead backtest"
          + (": it looks better than any real forecast can be. See review/02." if leak < honest_gbm else "; see review/02.")]
    (a.out / "forecast.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
