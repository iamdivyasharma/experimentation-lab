"""Case 3: what did the January 2025 Manhattan congestion charge do to taxi pickups inside the zone?

    python scripts/run_causal.py --trips "data/tlc/yellow_tripdata_*.parquet" --zones data/tlc/taxi_zone_lookup.csv
Writes reports/causal.md and reports/causal.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from explab import causal
from explab.data import tlc_crz_zones, tlc_daily

POLICY = "2025-01-05"


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.2g}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trips", required=True)
    p.add_argument("--zones", required=True)
    p.add_argument("--pre-start", default="2024-01-01")
    p.add_argument("--history-start", default="2023-01-01", help="extra year for the seasonal design and its placebo")
    p.add_argument("--post-end", default="2025-12-31")
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)

    zones = tlc_crz_zones(a.trips, a.zones)
    daily = tlc_daily(a.trips, a.zones).pivot(index="day", columns="grp", values="trips")
    full = daily.loc[a.history_start:a.post_end].iloc[:-1]
    gap_full = causal.log_gap(full["crz"], full["manhattan_other"])
    daily = full.loc[a.pre_start:]
    gap = gap_full.loc[a.pre_start:]
    sea = causal.seasonal_did(gap_full, POLICY)
    myoy = causal.monthly_yoy(gap_full)
    res = causal.did(gap, POLICY)
    trend = causal.pre_trend(gap, POLICY)
    plac = causal.placebo(gap, POLICY, ["2024-04-01", "2024-07-01", "2024-10-01"])
    ev = causal.event_study(gap, POLICY)
    naive = causal.naive_before_after(daily["crz"], POLICY)
    yoy = float((daily["crz"].loc["2025-01-05":"2025-04-04"].mean() / daily["crz"].loc["2024-01-05":"2024-04-04"].mean() - 1) * 100)
    crz = zones[zones.share_with_fee > 0.5]
    checks_failed = trend["p_value"] < 0.05 or bool((plac["p_value"] < 0.05).any())
    out = {"policy_date": POLICY, "crz_zones": crz.to_dict("records"), "did": res, "pre_trend": trend,
           "placebo": plac.to_dict("records"), "event_study": ev.to_dict("records"),
           "naive_before_after_90d_pct": naive, "crz_year_over_year_q1_pct": yoy,
           "seasonal_did": sea, "monthly_yoy": myoy.to_dict("records")}
    (a.out / "causal.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    L = ["# Case 3: effect of the congestion charge on taxi pickups inside the zone", "",
         f"Policy start {POLICY}. Treated: pickups in the {len(crz)} zones where most 2025 trips paid the congestion fee "
         f"(found in the data, e.g. {', '.join(crz.zone_name.head(4))}). Comparison: pickups elsewhere in Manhattan. "
         f"Data {daily.index.min().date()} to {daily.index.max().date()}.", "",
         "## Main result: seasonal difference-in-differences",
         "Each day's zone-vs-rest gap is compared with the same weekday 52 weeks earlier, so the gap's own yearly cycle cancels. "
         "The year before the policy (2024 vs 2023) is the placebo: it should show no change.", "",
         f"- **Effect: {sea['effect_pct']:+.1f}%** pickups inside the zone relative to the rest of Manhattan (95% CI {sea['ci_low_pct']:+.1f}% to "
         f"{sea['ci_high_pct']:+.1f}%, p {fmt_p(sea['p_value'])}), net of the year-before trend.",
         f"- Placebo year (2024 vs 2023): {sea['placebo_year_pct']:+.1f}% (95% CI {sea['placebo_ci_low_pct']:+.1f}% to {sea['placebo_ci_high_pct']:+.1f}%), "
         f"{'consistent with no pre-existing change' if sea['placebo_p'] > 0.05 else 'not zero: a trend was already under way, which the effect above nets out'}.",
         f"- Year-over-year change in the gap after the policy, without the trend adjustment: {sea['yoy_gap_change_pct']:+.1f}%.", "",
         "## First attempt: plain difference-in-differences (2024 baseline)", "",
         f"Estimate {res['effect_pct']:+.1f}% (95% CI {res['ci_low_pct']:+.1f}% to {res['ci_high_pct']:+.1f}%, p {fmt_p(res['p_value'])}). "
         + ("Its checks fail (placebo dates or pre-trend show 'effects' where there was no policy), so it is not the answer."
            if checks_failed else "Its checks pass, and it agrees with the seasonal design."), "",
         "| Check | Result | Reading |", "| --- | --- | --- |",
         f"| Pre-period trend in the gap | {trend['slope_per_30d_pct']:+.2f}% per 30 days (p = {trend['p_value']:.2g}) | parallel trends {'plausible' if abs(trend['slope_per_30d_pct']) < 0.5 else 'questionable: interpret with care'} |"]
    L += [f"| Placebo policy on {r['fake_date']} | {r['effect_pct']:+.1f}% (p = {r['p_value']:.2g}) | should be near zero |" for r in plac.to_dict("records")]
    L += [f"| Standard error: naive OLS vs Newey-West | {res['se_naive_ols']:.4f} vs {res['se_hac']:.4f} | {'naive errors too small: daily gaps are autocorrelated' if res['se_hac'] > 1.1 * res['se_naive_ols'] else 'little autocorrelation in this series'} |", "",
          "**Two tempting but wrong answers** (see review/03):",
          f"- Before/after on the zone alone (90 days each side): {naive:+.1f}%. Mixes the policy with winter seasonality.",
          f"- Year over year for the zone alone (Q1 2025 vs Q1 2024): {yoy:+.1f}%. Mixes the policy with the citywide trend.", "",
          "## Month by month: gap vs the same month a year earlier", "",
          "| Month | Change in zone-vs-rest gap |", "| --- | --- |"]
    L += [f"| {r['month']} | {r['gap_change_vs_year_before_pct']:+.1f}% |" for r in myoy.to_dict("records") if r["month"] >= "2024-01"]
    (a.out / "causal.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
