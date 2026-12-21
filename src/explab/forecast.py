"""Daily demand forecasting with an honest backtest.

Models, simplest first, so every gain is measured against something:
- seasonal naive: same weekday last week
- ETS (Holt-Winters, weekly seasonality)
- gradient boosting on lagged demand + calendar features ("direct" for a 7-day horizon: only lags
  of 7+ days, so no feature uses a value that would not be known at forecast time)

Backtest: rolling origin. At each origin the models see only data before it and forecast the next
7 days. Metrics: MAE, RMSE, MAPE, sMAPE and MASE (error relative to seasonal naive), plus the
coverage of 80% prediction intervals built from earlier backtest errors.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON = 7


def metrics(y: np.ndarray, yhat: np.ndarray, scale: float | None = None) -> dict[str, float]:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = yhat - y
    out = {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err) / np.abs(y)) * 100) if np.all(y != 0) else float("nan"),
        "sMAPE_%": float(np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(yhat))) * 100),
        "bias": float(np.mean(err)),
    }
    if scale:
        out["MASE"] = out["MAE"] / scale
    return out


def calendar(idx: pd.DatetimeIndex, holidays: set[pd.Timestamp] | None = None) -> pd.DataFrame:
    hol = holidays or set()
    return pd.DataFrame({
        "dow": idx.day_of_week, "month": idx.month, "doy": idx.day_of_year,
        "holiday": [d.normalize() in hol for d in idx],
    }, index=idx)


def us_holidays(years: range) -> set[pd.Timestamp]:
    from pandas.tseries.holiday import USFederalHolidayCalendar

    cal = USFederalHolidayCalendar()
    return set(cal.holidays(start=f"{min(years)}-01-01", end=f"{max(years)}-12-31"))


def lag_features(y: pd.Series, holidays: set[pd.Timestamp]) -> pd.DataFrame:
    """Features for predicting day t that are all known 7 days before t."""
    f = calendar(y.index, holidays)
    for lag in (7, 14, 21, 28, 364):
        f[f"lag_{lag}"] = y.shift(lag)
    f["mean_7_lag7"] = y.shift(7).rolling(7).mean()
    f["mean_28_lag7"] = y.shift(7).rolling(28).mean()
    return f


def seasonal_naive(train: pd.Series, horizon: int = HORIZON) -> np.ndarray:
    return train.iloc[-7:].to_numpy()[np.arange(horizon) % 7]


def ets(train: pd.Series, horizon: int = HORIZON) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(train.to_numpy(), trend="add", damped_trend=True, seasonal="mul",
                                 seasonal_periods=7, initialization_method="estimated").fit()
    return m.forecast(horizon)


class GBM:
    def __init__(self, holidays: set[pd.Timestamp]) -> None:
        self.holidays = holidays

    def forecast(self, y_hist: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
        """Train on history, predict `dates` (all within 7 days after the last observed day)."""
        full = pd.concat([y_hist, pd.Series(np.nan, index=dates)])
        feats = lag_features(full, self.holidays)
        train = feats.loc[y_hist.index].assign(y=y_hist).dropna(subset=["lag_7", "lag_28", "mean_28_lag7"])
        # Target = log(y / recent level). Trees cannot extrapolate a trend; predicting the ratio to
        # the last known 28-day mean lets the level carry the trend and the trees model the pattern.
        level = train["mean_28_lag7"]
        rel = feats.drop(columns="mean_28_lag7").copy()
        for c in [c for c in rel.columns if c.startswith(("lag_", "mean_"))]:
            rel[c] = rel[c] / feats["mean_28_lag7"]
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
        model.fit(rel.loc[train.index], np.log(train["y"] / level))
        return feats.loc[dates, "mean_28_lag7"].to_numpy() * np.exp(model.predict(rel.loc[dates]))


def backtest(y: pd.Series, n_origins: int = 26, step: int = 7, min_train: int = 365) -> pd.DataFrame:
    """Rolling-origin evaluation. Returns one row per (origin, day, model)."""
    y = y.asfreq("D")
    holidays = us_holidays(range(y.index.min().year, y.index.max().year + 2))
    gbm = GBM(holidays)
    last_origin = len(y) - HORIZON
    origins = [last_origin - i * step for i in range(n_origins)][::-1]
    origins = [o for o in origins if o >= min_train]
    rows = []
    for o in origins:
        train, test = y.iloc[:o], y.iloc[o:o + HORIZON]
        preds = {"seasonal_naive": seasonal_naive(train), "ets": ets(train), "gbm": gbm.forecast(train, test.index)}
        for name, p in preds.items():
            for d, actual, pred in zip(test.index, test.to_numpy(), p, strict=True):
                rows.append({"origin": y.index[o], "date": d, "h": (d - y.index[o]).days + 1,
                             "model": name, "actual": actual, "pred": float(pred)})
    return pd.DataFrame(rows)


def summarise_backtest(bt: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Metrics per model. MASE scale = in-sample MAE of the seasonal naive forecast."""
    scale = float(np.mean(np.abs(y.diff(7).dropna())))
    rows = [{"model": m, **metrics(g["actual"], g["pred"], scale)} for m, g in bt.groupby("model")]
    return pd.DataFrame(rows).sort_values("MAE")


def interval_coverage(bt: pd.DataFrame, model: str = "gbm", level: float = 0.8, warmup: int = 8) -> dict[str, float]:
    """80% intervals from the empirical quantiles of *earlier* origins' relative errors (no peeking),
    then the share of later actuals that fall inside."""
    g = bt[bt["model"] == model].sort_values(["origin", "date"]).copy()
    g["rel_err"] = g["actual"] / g["pred"] - 1
    origins = sorted(g["origin"].unique())
    hits, widths = [], []
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    for i, o in enumerate(origins[warmup:], warmup):
        past = g[g["origin"].isin(origins[:i])]["rel_err"]
        lo, hi = past.quantile(lo_q), past.quantile(hi_q)
        cur = g[g["origin"] == o]
        hits += list((cur["actual"] >= cur["pred"] * (1 + lo)) & (cur["actual"] <= cur["pred"] * (1 + hi)))
        widths.append(hi - lo)
    return {"level": level, "coverage": float(np.mean(hits)) if hits else float("nan"),
            "mean_width_pct": float(np.mean(widths) * 100) if widths else float("nan"), "n": len(hits)}


def random_split_mae(y: pd.Series, folds: int = 5, seed: int = 0) -> float:
    """The *wrong* way, for the review casebook: shuffle days into K folds. Neighbouring days leak
    into training, so the error looks better than any real forecast can achieve."""
    from sklearn.model_selection import KFold

    holidays = us_holidays(range(y.index.min().year, y.index.max().year + 2))
    f = calendar(y.index, holidays)
    for lag in (1, 7):  # lag 1 is unavailable 7 days ahead; random splits never notice
        f[f"lag_{lag}"] = y.shift(lag)
    f = f.assign(y=y).dropna()
    errs = []
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(f):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
        m.fit(f.iloc[tr].drop(columns="y"), f.iloc[tr]["y"])
        errs.append(np.abs(m.predict(f.iloc[te].drop(columns="y")) - f.iloc[te]["y"]).mean())
    return float(np.mean(errs))


def clean_daily(y: pd.Series, min_share: float = 0.3, max_fill: int = 3) -> tuple[pd.Series, dict]:
    """Keep the last contiguous stretch of complete days.

    A day with fewer than `min_share` x the median trips is treated as missing (a month whose file is
    absent still has a few mis-dated trips from other files, which look like near-zero demand and
    wreck MAPE and RMSE). Gaps up to `max_fill` days are interpolated; the series starts after the
    last longer gap, so no model is trained across months of missing data.
    """
    y = y.asfreq("D")
    ok = y >= min_share * y.median()
    y = y.where(ok)
    missing = y.isna()
    runs = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(runs).transform("sum")
    long_gap = missing & (run_len > max_fill)
    last_valid = y.last_valid_index()
    gaps_before_end = long_gap[long_gap.index < last_valid]
    start = gaps_before_end[gaps_before_end].index.max() + pd.Timedelta(days=1) if gaps_before_end.any() else y.first_valid_index()
    out = y.loc[start:last_valid].interpolate(limit=max_fill)
    info = {"dropped_days": int((~ok).sum()), "start": str(start.date()), "end": str(last_valid.date()),
            "long_gaps": [str(d.date()) for d in long_gap[long_gap].index[:1]] + ([f"... {int(long_gap.sum())} days in total"] if long_gap.any() else [])}
    return out.dropna(), info
