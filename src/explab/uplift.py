"""Uplift modelling: who should get the treatment?

An A/B test gives the average effect. Uplift models estimate the effect per user, so a campaign
can target the users it actually changes. T-learner: one model per arm, uplift = p_t(x) - p_c(x).
Evaluated with the Qini curve on held-out data (you never observe a single user's uplift, so
evaluation must be done on groups).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


class TLearner:
    def __init__(self, **params) -> None:
        defaults = {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31, "random_state": 0}
        self.m_c = HistGradientBoostingClassifier(**{**defaults, **params})
        self.m_t = HistGradientBoostingClassifier(**{**defaults, **params})

    def fit(self, x: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> TLearner:
        t = np.asarray(treatment).astype(bool)
        self.m_c.fit(x[~t], y[~t])
        self.m_t.fit(x[t], y[t])
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.m_t.predict_proba(x)[:, 1] - self.m_c.predict_proba(x)[:, 1]


def qini_curve(uplift: np.ndarray, treatment: np.ndarray, y: np.ndarray, bins: int = 20) -> pd.DataFrame:
    """Cumulative incremental conversions when targeting the top-k% by predicted uplift.

    incremental(k) = conv_t(k) - conv_c(k) * n_t(k) / n_c(k): treated conversions minus what the
    same number of users would have converted anyway, estimated from controls in the same slice.
    """
    order = np.argsort(-uplift)
    t = np.asarray(treatment)[order].astype(bool)
    yy = np.asarray(y)[order]
    n = len(yy)
    rows = []
    for k in np.linspace(0, 1, bins + 1):
        m = round(k * n)
        nt, nc = t[:m].sum(), (~t[:m]).sum()
        ct, cc = yy[:m][t[:m]].sum(), yy[:m][~t[:m]].sum()
        inc = ct - (cc * nt / nc if nc else 0.0)
        rows.append({"share_targeted": k, "incremental": float(inc)})
    df = pd.DataFrame(rows)
    df["random"] = df["share_targeted"] * df["incremental"].iloc[-1]
    return df


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the model's Qini curve and random targeting, normalised by the total incremental
    conversions. 0 = no better than random; higher = better ranking of who responds."""
    total = curve["incremental"].iloc[-1]
    gain = np.trapezoid(curve["incremental"] - curve["random"], curve["share_targeted"])
    return float(gain / abs(total)) if total else float("nan")


def uplift_by_decile(uplift: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Observed treatment effect inside each predicted-uplift decile (decile 1 = highest predicted)."""
    df = pd.DataFrame({"u": uplift, "t": np.asarray(treatment).astype(bool), "y": y})
    df["decile"] = pd.qcut(-df["u"].rank(method="first"), 10, labels=range(1, 11))
    g = df.groupby("decile", observed=True)
    out = pd.DataFrame({
        "predicted_uplift": g["u"].mean(),
        "rate_treated": g.apply(lambda d: d.loc[d.t, "y"].mean(), include_groups=False),
        "rate_control": g.apply(lambda d: d.loc[~d.t, "y"].mean(), include_groups=False),
        "n": g.size(),
    })
    out["observed_uplift"] = out["rate_treated"] - out["rate_control"]
    return out.reset_index()
