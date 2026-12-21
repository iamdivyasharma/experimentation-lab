"""Review casebook: common analytical mistakes, each shown with numbers from this repo's own runs.

    python scripts/run_review.py        # after the three case scripts; writes review/README.md
Each entry: the claim a careless (or AI-generated) analysis would make, why it is wrong, and the
correct statement.
"""

from __future__ import annotations

import json
from pathlib import Path

from explab import abtest

R = Path("reports")


def fp(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def load(name: str) -> dict | None:
    p = R / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    ab, fc, ca = load("abtest"), load("forecast"), load("causal")
    base = ab["readout"]["conversion"]["rate_control"] if ab else 0.002
    peek = abtest.peeking_false_positive_rate(max(base, 0.01), 5_000, 28, sims=2_000)
    L = ["# Review casebook: how analyses go wrong", "",
         "Each case: the flawed claim, what is wrong, and the corrected statement. Numbers come from this repo's runs.", "",
         "## 01. Stopping an A/B test the first day it looks significant",
         f"**Flawed:** \"We checked daily and stopped when p < 0.05.\" **Problem:** in {2_000:,} simulated A/A tests (no real effect), checking daily for "
         f"28 days and stopping at the first p < 0.05 declared a winner {peek['fpr_peeking_daily'] * 100:.0f}% of the time, versus "
         f"{peek['fpr_fixed_horizon'] * 100:.0f}% when checked once at the planned end. **Correct:** fix the sample size in advance "
         "(see the sample-size table in Case 1), or use a sequential test designed for repeated looks.", ""]
    if ab:
        c, v = ab["readout"]["conversion"], ab["readout"]["visit"]
        s, sw = ab["srm"], ab["srm_if_assumed_50_50"]
        L += ["## 02. Sample-ratio check against the wrong design",
              f"**Flawed:** \"Sample ratio mismatch ({fp(sw['p_value'])}), the test is broken.\" **Problem:** the test was designed 85/15, "
              f"not 50/50. Against the real design the split is {'fine' if s['p_value'] > 0.001 else 'also off'} ({fp(s['p_value'])}). **Correct:** always test the observed split "
              "against the planned allocation; a genuine mismatch (p < 0.001) means the effect estimate cannot be trusted.", "",
              "## 03. Relative lift without the base rate or the interval",
              f"**Flawed:** \"Treatment raised conversion by {c['relative_lift'] * 100:.0f}%.\" **Problem:** the absolute change is "
              f"{c['diff'] * 100:+.3f} percentage points on a {c['rate_control'] * 100:.3f}% base, and the relative lift's 95% interval is "
              f"{c['rel_ci_low'] * 100:+.0f}% to {c['rel_ci_high'] * 100:+.0f}%. **Correct:** report absolute and relative effects, both "
              f"with intervals. (Visits: {v['diff'] * 100:+.2f} pp, {v['relative_lift'] * 100:+.0f}%.)", ""]
    if fc:
        bt = {r["model"]: r for r in fc["backtest"]}
        L += ["## 04. Forecast accuracy from a shuffled split",
              f"**Flawed:** \"Cross-validated MAE is {fc['random_split_mae']:,.0f} trips/day.\" **Problem:** shuffling days lets the model "
              "train on the days around each test day and use yesterday's value, which does not exist 7 days ahead. "
              f"The rolling-origin backtest, which only uses past data, gives MAE {fc['rolling_origin_gbm_mae']:,.0f}"
              + (" — the shuffled number was flattering. " if fc['random_split_mae'] < fc['rolling_origin_gbm_mae']
                 else "; here the shuffled split did not flatter the model, but its number still answers the wrong question. ")
              + "**Correct:** evaluate forecasts with a time-ordered backtest at the horizon you will use.", "",
              "## 05. Choosing a forecast without a naive baseline",
              f"**Flawed:** \"The model's MAPE is {bt['gbm']['MAPE_%']:.1f}%, so it is accurate.\" **Problem:** accuracy means nothing "
              f"without a baseline: 'same day last week' already gets {bt['seasonal_naive']['MAPE_%']:.1f}%. MASE (error relative to that "
              f"baseline) is {bt['gbm']['MASE']:.2f} for gradient boosting and {bt['ets']['MASE']:.2f} for exponential smoothing. "
              "**Correct:** report error relative to a naive forecast, and prefer the simpler model when the gain is small. "
              "MAPE also explodes on low-volume series (division by small actuals), so use MAE/MASE for those.", ""]
    if ca:
        d = ca["did"]
        L += ["## 06. Attributing a before/after change to a policy",
              f"**Flawed:** \"Pickups in the zone changed {ca['naive_before_after_90d_pct']:+.1f}% after the charge started.\" **Problem:** "
              "the 90 days before (autumn) and after (winter) differ for reasons that have nothing to do with the policy. A year-over-year "
              f"comparison ({ca['crz_year_over_year_q1_pct']:+.1f}%) still includes the citywide trend. **Correct:** compare with a group "
              f"the policy did not target, and check the design: a plain difference-in-differences gave {d['effect_pct']:+.1f}% but failed its "
              "placebo tests (the zone-vs-rest gap is seasonal)"
              + (f"; the seasonal design, validated on a placebo year, gives {ca['seasonal_did']['effect_pct']:+.1f}% "
                 f"(95% CI {ca['seasonal_did']['ci_low_pct']:+.1f}% to {ca['seasonal_did']['ci_high_pct']:+.1f}%) after removing a "
                 f"pre-existing {ca['seasonal_did']['placebo_year_pct']:+.1f}% trend." if "seasonal_did" in ca else "."), "",
              "## 07. Confidence intervals that ignore autocorrelation",
              f"**Flawed:** an interval from plain OLS on daily data (SE {d['se_naive_ols']:.4f}). **Problem:** consecutive days are "
              f"correlated, so the data can hold less independent information than the row count suggests. **Correct:** Newey-West (HAC) SE "
              f"{d['se_hac']:.4f}" + (", wider, as expected" if d['se_hac'] > d['se_naive_ols'] else
              " (here no wider: the daily gap shows little autocorrelation, which is worth checking rather than assuming)")
              + ", or aggregate to weeks.", ""]
    if ab and "balance" in ab and ab.get("cupac", {}).get("visit"):
        b, cu = ab["balance"], ab["cupac"]["visit"]
        raw, adj = cu["raw"]["diff"], cu["adjusted"]["diff"]
        if b.get("statistically_imbalanced") and not b.get("practically_imbalanced"):
            L += ["## 09. \"Balanced\" by the rule of thumb",
                  f"**Flawed:** \"Largest standardised difference is {b['max_smd']:.3f}, under 0.1, so the arms are balanced.\" **Problem:** the 0.1 rule "
                  f"ignores sample size. At this size chance alone gives about {b['chance_smd']:.3f}, so {b['max_smd']:.3f} is a real difference "
                  f"(z = {b['max_z']:.0f}). It mattered: variance reduction with a covariate built from these features moved the visit estimate "
                  f"from {raw * 100:+.2f} to {adj * 100:+.2f} pp, which a valid adjustment never does. **Correct:** test balance against chance "
                  "as well as against a rule of thumb, find out when features were recorded, and report the range until that is settled.", ""]
    L += ["## 08. Calling a model comparison an A/B test",
          "**Flawed:** \"We A/B tested two models offline and B won.\" **Problem:** an offline comparison on the same historical data "
          "measures predictive accuracy, not the causal effect of deploying a model on users. **Correct:** call it a backtest or offline "
          "evaluation; an A/B test randomises users (or time slots) between variants in production and measures a business outcome."]
    Path("review").mkdir(exist_ok=True)
    Path("review/README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
