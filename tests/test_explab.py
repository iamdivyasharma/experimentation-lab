"""Statistical methods checked against cases with known answers."""

import numpy as np
import pandas as pd
import pytest

from explab import abtest, causal, forecast, uplift


def test_two_proportion_matches_textbook():
    r = abtest.two_proportion(200, 10_000, 250, 10_000)
    assert r.diff == pytest.approx(0.005)
    assert r.p_value == pytest.approx(0.0168, abs=2e-3)  # pooled z ~ 2.39
    assert r.ci_low < r.diff < r.ci_high
    assert r.rel_ci_low < r.relative_lift < r.rel_ci_high


def test_srm_flags_a_broken_split_only():
    assert abtest.srm_check(15_000, 85_000, 0.85)["p_value"] > 0.05
    assert abtest.srm_check(15_000, 85_000, 0.5)["p_value"] < 1e-6
    assert abtest.srm_check(15_600, 84_400, 0.85)["p_value"] < 1e-3


def test_sample_size_gives_the_planned_power():
    n = abtest.min_sample_size(0.03, 0.10)
    assert abtest.power(0.03, 0.10, n["n_control"], n["n_treatment"]) == pytest.approx(0.8, abs=0.01)
    assert abtest.min_sample_size(0.03, 0.05)["total"] > 3.5 * n["total"]  # half the effect, ~4x the users


def test_cuped_reduces_variance_without_bias():
    rng = np.random.default_rng(0)
    n = 40_000
    x = rng.normal(size=n)
    t = rng.random(n) < 0.5
    y = 2 * x + 0.1 * t + rng.normal(size=n)
    y_adj, red = abtest.cuped(y, x)
    raw, adj = abtest.mean_diff(y[~t], y[t]), abtest.mean_diff(y_adj[~t], y_adj[t])
    assert red == pytest.approx(0.8, abs=0.02)
    assert adj["se"] < 0.5 * raw["se"]
    assert adj["diff"] == pytest.approx(0.1, abs=3 * adj["se"])


def test_peeking_inflates_false_positives():
    r = abtest.peeking_false_positive_rate(0.05, 2_000, 20, sims=1_000)
    assert r["fpr_fixed_horizon"] == pytest.approx(0.05, abs=0.02)
    assert r["fpr_peeking_daily"] > 2.5 * r["fpr_fixed_horizon"]


def test_uplift_model_finds_the_responders():
    rng = np.random.default_rng(1)
    n = 60_000
    x = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n)})
    t = rng.random(n) < 0.5
    p = 0.05 + 0.10 * t * (x["f0"] > 1)  # only users with f0 > 1 respond
    y = (rng.random(n) < p).astype(int)
    m = uplift.TLearner(max_iter=100).fit(x, t, y)
    u = m.predict(x)
    assert uplift.qini_coefficient(uplift.qini_curve(u, t, y)) > 0.2
    d = uplift.uplift_by_decile(u, t, y)
    assert d.loc[0, "observed_uplift"] > d.loc[9, "observed_uplift"] + 0.05


def _series(days=800, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days, freq="D")
    weekly = np.array([0.9, 0.95, 1.0, 1.05, 1.15, 1.2, 0.75])[idx.day_of_week]
    level = 100_000 * (1 + 0.0002 * np.arange(days))
    return pd.Series(level * weekly * rng.lognormal(0, 0.03, days), index=idx)


def test_backtest_is_honest_and_unbiased():
    y = _series()
    bt = forecast.backtest(y, n_origins=8)
    s = forecast.summarise_backtest(bt, y).set_index("model")
    assert s.loc["ets", "MAE"] < s.loc["seasonal_naive", "MAE"]
    assert abs(s.loc["gbm", "bias"]) < 0.01 * y.mean()  # trend handled despite trees not extrapolating
    assert set(bt["h"]) == set(range(1, 8))
    assert (bt["date"] > bt["origin"] - pd.Timedelta(days=1)).all()  # never forecasts the past
    cov = forecast.interval_coverage(bt, warmup=3)
    assert 0.5 < cov["coverage"] <= 1.0


def test_did_recovers_a_known_effect_and_placebos_are_null():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2024-01-01", "2025-06-30", freq="D")
    common = 50_000 * np.array([0.9, 1, 1, 1.05, 1.2, 1.1, 0.8])[idx.day_of_week] * rng.lognormal(0, 0.05, len(idx))
    post = idx >= "2025-01-05"
    treated = pd.Series(0.6 * common * np.where(post, 0.9, 1.0) * rng.lognormal(0, 0.02, len(idx)), index=idx)
    control = pd.Series(common * rng.lognormal(0, 0.02, len(idx)), index=idx)
    gap = causal.log_gap(treated, control)
    r = causal.did(gap, "2025-01-05")
    assert r["effect_pct"] == pytest.approx(-10, abs=1.0)
    assert r["ci_low_pct"] < -10 < r["ci_high_pct"]
    assert abs(causal.pre_trend(gap, "2025-01-05")["slope_per_30d_pct"]) < 0.3
    assert (causal.placebo(gap, "2025-01-05", ["2024-06-01"])["effect_pct"].abs() < 1.5).all()


def test_metrics():
    m = forecast.metrics([100, 200], [110, 190], scale=20)
    assert m["MAE"] == 10 and m["MASE"] == 0.5 and m["MAPE_%"] == pytest.approx(7.5)


def test_seasonal_did_removes_a_seasonal_gap():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    season = 0.10 * np.sin(2 * np.pi * idx.day_of_year / 365)  # treated share swings with the season
    post = idx >= "2025-01-05"
    gap = pd.Series(season + np.where(post, np.log(0.92), 0.0) + rng.normal(0, 0.02, len(idx)), index=idx)
    sea = causal.seasonal_did(gap, "2025-01-05")
    assert sea["effect_pct"] == pytest.approx(-8, abs=1.0)
    assert abs(sea["placebo_year_pct"]) < 1.0
    assert abs(causal.placebo(gap["2024":], "2025-01-05", ["2024-07-01"])["effect_pct"].iloc[0]) > 3  # plain design fails its placebo


def test_clean_daily_drops_incomplete_months():
    y = _series(500)
    y.iloc[200:230] = 15  # a month whose file is missing: only stray trips
    y.iloc[-20:] = 8      # the newest month, not yet complete
    clean, _ = forecast.clean_daily(y)
    assert clean.min() > 1_000
    assert clean.index.min() == y.index[230] and clean.index.max() == y.index[-21]


def test_balance_check_detects_features_that_predict_treatment():
    rng = np.random.default_rng(4)
    n = 20_000
    t = rng.random(n) < 0.85
    ok = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    bad = ok.assign(b=ok["b"] + 0.5 * t)  # a feature recorded after treatment
    assert abtest.balance_check(ok, t)["treatment_auc"] < 0.53
    r = abtest.balance_check(bad, t)
    assert r["treatment_auc"] > 0.55 and r["smd"]["b"] > 0.3  # 0.55 = the flag used in the readout


def test_small_but_real_imbalance_is_flagged_statistically_not_practically():
    rng = np.random.default_rng(5)
    n = 400_000
    t = rng.random(n) < 0.85
    x = pd.DataFrame({"a": rng.normal(size=n) + 0.04 * t, "b": rng.normal(size=n)})  # SMD 0.04: under 0.1, far above chance
    r = abtest.balance_check(x, t)
    assert not r["practically_imbalanced"] and r["statistically_imbalanced"]
    clean = abtest.balance_check(pd.DataFrame({"a": rng.normal(size=n)}), t)
    assert not clean["statistically_imbalanced"]
