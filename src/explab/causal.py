"""Difference-in-differences for a policy change observed in daily data.

Setup: a treated group (trips starting inside a priced zone) and a comparison group (trips
starting outside it), before and after the policy date. Working on the daily log gap
    g_t = log(treated_t) - log(control_t)
removes everything that moves both groups alike (weather, holidays, citywide demand). The effect is
the change in the gap: DiD = mean(g | after) - mean(g | before), reported as a % change.

Standard errors: daily gaps are autocorrelated, so plain OLS errors are too small; Newey-West
(HAC) errors are used. Credibility checks: the pre-period gap must have no trend (parallel
trends), and placebo dates inside the pre-period must show no "effect".
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_gap(treated: pd.Series, control: pd.Series) -> pd.Series:
    df = pd.concat({"t": treated, "c": control}, axis=1).dropna()
    df = df[(df["t"] > 0) & (df["c"] > 0)]
    return np.log(df["t"]) - np.log(df["c"])


def did(gap: pd.Series, policy_date: str | pd.Timestamp, maxlags: int = 7) -> dict[str, float]:
    import statsmodels.api as sm

    post = (gap.index >= pd.Timestamp(policy_date)).astype(float)
    dow = pd.get_dummies(gap.index.day_of_week, prefix="dow", drop_first=True, dtype=float)
    x = sm.add_constant(pd.DataFrame({"post": post}, index=gap.index).join(dow.set_index(gap.index)))
    fit = sm.OLS(gap.to_numpy(), x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    b, se = float(fit.params["post"]), float(fit.bse["post"])
    naive_se = float(sm.OLS(gap.to_numpy(), x).fit().bse["post"])
    return {"did_log": b, "effect_pct": (np.exp(b) - 1) * 100,
            "ci_low_pct": (np.exp(b - 1.96 * se) - 1) * 100, "ci_high_pct": (np.exp(b + 1.96 * se) - 1) * 100,
            "p_value": float(fit.pvalues["post"]), "se_hac": se, "se_naive_ols": naive_se,
            "n_pre": int((post == 0).sum()), "n_post": int((post == 1).sum())}


def pre_trend(gap: pd.Series, policy_date: str | pd.Timestamp, maxlags: int = 7) -> dict[str, float]:
    """Slope of the gap per 30 days before the policy. A slope distinguishable from zero means the
    groups were already diverging, and the DiD would attribute that drift to the policy."""
    import statsmodels.api as sm

    pre = gap[gap.index < pd.Timestamp(policy_date)]
    t = (pre.index - pre.index[0]).days.to_numpy() / 30.0
    fit = sm.OLS(pre.to_numpy(), sm.add_constant(t)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {"slope_per_30d_pct": float(fit.params[1] * 100), "p_value": float(fit.pvalues[1])}


def placebo(gap: pd.Series, policy_date: str | pd.Timestamp, fake_dates: list[str]) -> pd.DataFrame:
    """Re-run the DiD on pre-period data only, pretending the policy started on each fake date."""
    pre = gap[gap.index < pd.Timestamp(policy_date)]
    rows = []
    for d in fake_dates:
        if pre.index.min() < pd.Timestamp(d) < pre.index.max():
            r = did(pre, d)
            rows.append({"fake_date": d, "effect_pct": r["effect_pct"], "p_value": r["p_value"]})
    return pd.DataFrame(rows)


def event_study(gap: pd.Series, policy_date: str | pd.Timestamp) -> pd.DataFrame:
    """Monthly average gap relative to the pre-period mean: the picture behind the DiD number."""
    base = gap[gap.index < pd.Timestamp(policy_date)].mean()
    m = (gap - base).groupby(gap.index.to_period("M")).mean()
    return pd.DataFrame({"month": m.index.astype(str), "gap_vs_pre_pct": (np.exp(m.to_numpy()) - 1) * 100})


def naive_before_after(treated: pd.Series, policy_date: str | pd.Timestamp, window_days: int = 90) -> float:
    """The *wrong* comparison, for the review casebook: treated volume in the N days after vs the N
    days before, ignoring seasonality and everything else that changed."""
    d = pd.Timestamp(policy_date)
    before = treated[(treated.index >= d - pd.Timedelta(days=window_days)) & (treated.index < d)].mean()
    after = treated[(treated.index >= d) & (treated.index < d + pd.Timedelta(days=window_days))].mean()
    return float((after / before - 1) * 100)


def seasonal_did(gap: pd.Series, policy_date: str | pd.Timestamp, maxlags: int = 14) -> dict[str, float]:
    """DiD that also removes seasonality in the gap itself.

    When the treated/control ratio has its own yearly cycle (e.g. downtown busier in summer), a
    plain DiD compares post-policy winter with an all-season baseline and the seasonal pattern leaks
    into the estimate (it shows up as failed placebos). Here each day is compared with the same
    weekday 52 weeks earlier: d_t = g_t - g_{t-364}.
      - post: year after the policy vs the year before -> policy + any trend
      - pre:  the year before vs two years before      -> trend only (the placebo year)
    Effect = mean(d | post) - mean(d | pre), with Newey-West errors. mean(d | pre) itself is reported
    as the placebo: it should be close to zero if nothing else was changing.
    """
    import statsmodels.api as sm

    d = (gap - gap.shift(364, freq="D")).dropna()
    p = pd.Timestamp(policy_date)
    d = d[(d.index >= p - pd.Timedelta(days=364)) & (d.index < p + pd.Timedelta(days=364))]
    post = (d.index >= p).astype(float)
    x = sm.add_constant(pd.Series(post, index=d.index, name="post"))
    fit = sm.OLS(d.to_numpy(), x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    b, se = float(fit.params["post"]), float(fit.bse["post"])
    c, se_c = float(fit.params["const"]), float(fit.bse["const"])
    post_only = d[d.index >= p]
    return {"effect_pct": (np.exp(b) - 1) * 100, "ci_low_pct": (np.exp(b - 1.96 * se) - 1) * 100,
            "ci_high_pct": (np.exp(b + 1.96 * se) - 1) * 100, "p_value": float(fit.pvalues["post"]),
            "placebo_year_pct": (np.exp(c) - 1) * 100, "placebo_ci_low_pct": (np.exp(c - 1.96 * se_c) - 1) * 100,
            "placebo_ci_high_pct": (np.exp(c + 1.96 * se_c) - 1) * 100, "placebo_p": float(fit.pvalues["const"]),
            "yoy_gap_change_pct": (np.exp(post_only.mean()) - 1) * 100, "n_post": int(post.sum()), "n_pre": int((post == 0).sum())}


def monthly_yoy(gap: pd.Series) -> pd.DataFrame:
    """Gap in each month vs the same month a year earlier (seasonality removed)."""
    m = gap.groupby(gap.index.to_period("M")).mean()
    yoy = (m - m.shift(12)).dropna()
    return pd.DataFrame({"month": yoy.index.astype(str), "gap_change_vs_year_before_pct": (np.exp(yoy.to_numpy()) - 1) * 100})
