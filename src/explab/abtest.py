"""A/B test analysis for conversion-type metrics.

Everything an experiment readout needs, in the order a reviewer checks it:
1. sample ratio mismatch (is the split what was planned?) -> srm_check
2. effect with a confidence interval, absolute and relative -> two_proportion
3. was the test big enough? -> min_sample_size, power
4. variance reduction with a pre-experiment covariate -> cuped
5. what goes wrong if you peek at results daily and stop at p < 0.05 -> peeking_false_positive_rate
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ProportionResult:
    n_control: int
    n_treatment: int
    rate_control: float
    rate_treatment: float
    diff: float  # absolute, treatment - control
    ci_low: float
    ci_high: float
    relative_lift: float  # diff / rate_control
    rel_ci_low: float
    rel_ci_high: float
    z: float
    p_value: float

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def two_proportion(conv_c: int, n_c: int, conv_t: int, n_t: int, alpha: float = 0.05) -> ProportionResult:
    """Two-sided z-test (pooled SE for the test, unpooled SE for the interval).

    The relative-lift interval uses the delta method on log(p_t / p_c), which is asymmetric and
    stays valid when the control rate is small, unlike dividing the absolute interval by p_c.
    """
    p_c, p_t = conv_c / n_c, conv_t / n_t
    pooled = (conv_c + conv_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pooled if se_pooled > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    zc = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    if p_c > 0 and p_t > 0:
        se_log = np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c))
        log_ratio = np.log(p_t / p_c)
        rel_lo, rel_hi = np.exp(log_ratio - zc * se_log) - 1, np.exp(log_ratio + zc * se_log) - 1
    else:
        rel_lo = rel_hi = float("nan")
    return ProportionResult(n_c, n_t, p_c, p_t, diff, diff - zc * se, diff + zc * se,
                            diff / p_c if p_c else float("nan"), float(rel_lo), float(rel_hi), float(z), float(p))


def srm_check(n_c: int, n_t: int, expected_share_t: float = 0.5) -> dict[str, float]:
    """Chi-square test that the observed split matches the planned one. A tiny p-value (< 0.001)
    means assignment or logging is broken, and the effect estimate cannot be trusted."""
    total = n_c + n_t
    expected = np.array([total * (1 - expected_share_t), total * expected_share_t])
    chi2, p = stats.chisquare([n_c, n_t], expected)
    return {"observed_share_t": n_t / total, "expected_share_t": expected_share_t, "chi2": float(chi2), "p_value": float(p)}


def min_sample_size(base_rate: float, mde_relative: float, alpha: float = 0.05, power: float = 0.8,
                    share_t: float = 0.5) -> dict[str, int]:
    """Users needed to detect a relative lift `mde_relative` on `base_rate` (two-sided, unequal split allowed)."""
    p1, p2 = base_rate, base_rate * (1 + mde_relative)
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    k = share_t / (1 - share_t)  # n_t = k * n_c
    pbar = (p1 + k * p2) / (1 + k)
    num = (za * np.sqrt(pbar * (1 - pbar) * (1 + 1 / k)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / k)) ** 2
    n_c = int(np.ceil(num / (p2 - p1) ** 2))
    n_t = int(np.ceil(k * n_c))
    return {"n_control": n_c, "n_treatment": n_t, "total": n_c + n_t}


def power(base_rate: float, mde_relative: float, n_c: int, n_t: int, alpha: float = 0.05) -> float:
    """Probability of detecting a true relative lift `mde_relative` with these sample sizes."""
    p1, p2 = base_rate, base_rate * (1 + mde_relative)
    se = np.sqrt(p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t)
    za = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.sf(za - abs(p2 - p1) / se) + stats.norm.cdf(-za - abs(p2 - p1) / se))


def cuped(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED (Deng et al., 2013): y_adj = y - theta * (x - mean(x)), theta = cov(y, x) / var(x).

    x must be measured before assignment (or be unaffected by treatment), otherwise the adjustment
    removes part of the treatment effect. Theta is estimated on the pooled data, so the
    adjustment is the same for both groups. Returns the adjusted metric and the share of
    variance removed (= corr(x, y)^2).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    theta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    return y_adj, float(1 - np.var(y_adj, ddof=1) / np.var(y, ddof=1))


def mean_diff(y_c: np.ndarray, y_t: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Welch test on a (possibly CUPED-adjusted) continuous or binary metric."""
    diff = float(np.mean(y_t) - np.mean(y_c))
    se = float(np.sqrt(np.var(y_t, ddof=1) / len(y_t) + np.var(y_c, ddof=1) / len(y_c)))
    zc = stats.norm.ppf(1 - alpha / 2)
    p = float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else 1.0
    return {"diff": diff, "se": se, "ci_low": diff - zc * se, "ci_high": diff + zc * se, "p_value": p}


def peeking_false_positive_rate(base_rate: float, n_per_day: int, days: int, sims: int = 2000,
                                alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Simulate A/A tests (no true effect) checked once a day; stop at the first p < alpha.

    Returns the false-positive rate when peeking daily versus checking once at the end. With
    daily peeking the rate is several times alpha: this is why a fixed horizon (or a sequential
    method designed for repeated looks) is required.
    """
    rng = np.random.default_rng(seed)
    conv = rng.binomial(n_per_day, base_rate, size=(sims, days, 2)).cumsum(axis=1)
    n = n_per_day * np.arange(1, days + 1)[None, :]
    p_c, p_t = conv[..., 0] / n, conv[..., 1] / n
    pooled = (p_c + p_t) / 2
    se = np.sqrt(pooled * (1 - pooled) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (p_t - p_c) / se, 0.0)
    sig = 2 * stats.norm.sf(np.abs(z)) < alpha
    return {"alpha": alpha, "days": days, "fpr_peeking_daily": float(sig.any(axis=1).mean()),
            "fpr_fixed_horizon": float(sig[:, -1].mean())}


def balance_check(x, treatment, folds: int = 2, seed: int = 0) -> dict:
    """Are pre-treatment covariates distributed the same in both arms, as randomisation promises?

    - standardised mean difference (SMD) per feature: |mean_t - mean_c| / pooled sd; > 0.1 is the
      usual imbalance flag.
    - AUC of a classifier predicting treatment from the features, out of fold: 0.5 = arms
      indistinguishable. Well above 0.5 means the features carry information about assignment
      (broken randomisation, or features recorded after treatment), and covariate adjustment such as
      CUPED is then not valid.
    """
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    x = pd.DataFrame(x)
    t = np.asarray(treatment).astype(int)
    smd, z = {}, {}
    for c in x.columns:
        a, b = x[c].to_numpy()[t == 1], x[c].to_numpy()[t == 0]
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd[c] = float(abs(a.mean() - b.mean()) / sd) if sd > 0 else 0.0
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        z[c] = float(abs(a.mean() - b.mean()) / se) if se > 0 else 0.0
    score = np.zeros(len(t), float)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, t):
        m = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(x.iloc[tr], t[tr])
        score[te] = m.predict_proba(x.iloc[te])[:, 1]
    n1, n0 = int(t.sum()), int((1 - t).sum())
    auc = float(roc_auc_score(t, score))
    auc_se_null = np.sqrt((n0 + n1 + 1) / (12 * n0 * n1))  # Mann-Whitney SE when the arms are identical
    chance_smd = float(np.sqrt(1 / n1 + 1 / n0))  # typical |SMD| from chance alone at this size
    return {"max_smd": max(smd.values()), "smd": smd, "z": z, "max_z": max(z.values()), "treatment_auc": auc,
            "auc_z": float((auc - 0.5) / auc_se_null), "chance_smd": chance_smd,
            # practical: SMD > 0.1 or AUC > 0.55; statistical: more than chance allows (Bonferroni-ish z > 4)
            "practically_imbalanced": max(smd.values()) > 0.1 or auc > 0.55,
            "statistically_imbalanced": max(z.values()) > 4 or (auc - 0.5) / auc_se_null > 4}
