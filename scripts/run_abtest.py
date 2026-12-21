"""Case 1: readout of the Criteo incrementality test, then uplift targeting.

    python scripts/run_abtest.py --data data/criteo-uplift.csv.gz
Writes reports/abtest.md and reports/abtest.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from explab import abtest, uplift
from explab.data import criteo_arm_counts, criteo_sample

FEATURES = [f"f{i}" for i in range(12)]
DESIGN_SHARE_T = 0.85  # the test was designed 85% treated / 15% control


def readout(counts: pd.DataFrame, metric: str) -> abtest.ProportionResult:
    c, t = counts.set_index("treatment").loc[0], counts.set_index("treatment").loc[1]
    col = f"{metric}s"  # SQL columns: visits, conversions
    return abtest.two_proportion(int(c[col]), int(c["users"]), int(t[col]), int(t["users"]))


def cupac(df: pd.DataFrame, metric: str, folds: int = 2, seed: int = 0) -> tuple[dict, dict, float]:
    """CUPED with a model-based covariate (CUPAC): x = out-of-fold prediction of the metric from
    pre-treatment features. Features are unaffected by treatment, so the adjustment is unbiased."""
    x = np.zeros(len(df))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(df):
        m = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(df.iloc[tr][FEATURES], df.iloc[tr][metric])
        x[te] = m.predict_proba(df.iloc[te][FEATURES])[:, 1]
    y = df[metric].to_numpy(float)
    t = df["treatment"].to_numpy().astype(bool)
    raw = abtest.mean_diff(y[~t], y[t])
    y_adj, var_red = abtest.cuped(y, x)
    adj = abtest.mean_diff(y_adj[~t], y_adj[t])
    adj["covariate_mean_control"], adj["covariate_mean_treated"] = float(x[~t].mean()), float(x[t].mean())
    return raw, adj, var_red


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--sample", type=int, default=2_000_000)
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)

    counts = criteo_arm_counts(a.data)
    n_c, n_t = int(counts.loc[counts.treatment == 0, "users"].iloc[0]), int(counts.loc[counts.treatment == 1, "users"].iloc[0])
    srm = abtest.srm_check(n_c, n_t, DESIGN_SHARE_T)
    srm_wrong = abtest.srm_check(n_c, n_t, 0.5)
    res = {m: readout(counts, m) for m in ("visit", "conversion")}
    base_conv = res["conversion"].rate_control
    mde = {f"{int(x * 100)}%": abtest.min_sample_size(base_conv, x, share_t=DESIGN_SHARE_T) for x in (0.02, 0.05, 0.10, 0.20)}

    df = criteo_sample(a.data, a.sample)
    bal = abtest.balance_check(df[FEATURES], df["treatment"].to_numpy())
    cu = {m: cupac(df, m) for m in ("visit",)}

    tr = df.sample(frac=0.7, random_state=0)
    te = df.drop(tr.index)
    model = uplift.TLearner().fit(tr[FEATURES], tr["treatment"].to_numpy(), tr["visit"].to_numpy())
    u = model.predict(te[FEATURES])
    curve = uplift.qini_curve(u, te["treatment"].to_numpy(), te["visit"].to_numpy())
    deciles = uplift.uplift_by_decile(u, te["treatment"].to_numpy(), te["visit"].to_numpy())
    qini = uplift.qini_coefficient(curve)
    total_inc = curve["incremental"].iloc[-1]
    top30 = curve.loc[(curve.share_targeted - 0.3).abs().idxmin(), "incremental"]

    out = {"counts": counts.to_dict("records"), "srm": srm, "srm_if_assumed_50_50": srm_wrong,
           "readout": {m: r.__dict__ for m, r in res.items()}, "sample_size_for_mde": mde,
           "balance": bal, "cupac": {m: {"raw": r, "adjusted": adj, "variance_reduction": vr} for m, (r, adj, vr) in cu.items()},
           "uplift": {"qini": qini, "share_of_incremental_visits_from_top_30pct": float(top30 / total_inc),
                      "deciles": deciles.to_dict("records")}}
    (a.out / "abtest.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    def pct(v: float) -> str:
        return f"{v * 100:.3f}%"

    L = ["# Case 1: incrementality test readout (Criteo)", "",
         f"Users: {n_c:,} control, {n_t:,} treated.", "",
         "## 1. Sample ratio check",
         f"Observed treated share {srm['observed_share_t']:.4f} vs designed {DESIGN_SHARE_T}: chi-square p = {srm['p_value']:.3g}. "
         f"(Testing against 50/50 by mistake would give p = {srm_wrong['p_value']:.3g} and a false alarm.)", "",
         "## 2. Effect", "| Metric | Control | Treated | Absolute diff (95% CI) | Relative lift (95% CI) | p |", "| --- | --- | --- | --- | --- | --- |"]
    for m, r in res.items():
        L.append(f"| {m} | {pct(r.rate_control)} | {pct(r.rate_treatment)} | {r.diff * 100:+.3f} pp ({r.ci_low * 100:+.3f}, {r.ci_high * 100:+.3f}) | "
                 f"{r.relative_lift * 100:+.1f}% ({r.rel_ci_low * 100:+.1f}%, {r.rel_ci_high * 100:+.1f}%) | {r.p_value:.2g} |")
    L += ["", "## 3. How big a test would a smaller effect need? (conversion, 85/15 split, 80% power)",
          "| Relative lift to detect | Users needed |", "| --- | --- |"]
    L += [f"| {k} | {v['total']:,} |" for k, v in mde.items()]
    worst = sorted(bal["smd"].items(), key=lambda kv: -kv[1])[:3]
    if bal["practically_imbalanced"]:
        verdict = "**The arms differ materially on pre-treatment features**: treat every estimate below with caution."
    elif bal["statistically_imbalanced"]:
        verdict = (f"Small by the usual 0.1 rule, but **far beyond chance at this size** (chance alone gives about {bal['chance_smd']:.3f}; "
                   f"largest z = {bal['max_z']:.0f}, AUC z = {bal['auc_z']:.0f}). The arms are not exchangeable on these features. "
                   "Harmless for the headline only if the features are unrelated to the outcome, which section 5 tests.")
    else:
        verdict = "Balance holds, within what chance allows."
    L += ["", f"## 4. Covariate balance ({len(df):,}-user sample)",
          f"A classifier predicting treatment from the 12 user features reaches AUC {bal['treatment_auc']:.3f} out of fold (0.5 = arms "
          f"indistinguishable). Largest standardised mean differences: {', '.join(f'{k} {v:.3f}' for k, v in worst)}.", verdict, "",
          f"## 5. Variance reduction (CUPAC, {len(df):,}-user sample)"]
    for m, (r, adj, vr) in cu.items():
        moved = abs(adj["diff"] - r["diff"]) > 2 * r["se"]
        L.append(f"{m}: standard error {r['se'] * 100:.4f} pp → {adj['se'] * 100:.4f} pp ({vr * 100:.0f}% of variance removed, "
                 f"equivalent to {1 / (1 - vr):.1f}x the users). Estimate {r['diff'] * 100:+.3f} pp unadjusted vs {adj['diff'] * 100:+.3f} pp adjusted"
                 + (f": **the adjustment moved the estimate by more than 2 standard errors.** The covariate (a model's prediction of "
                    f"visits from the features) averages {adj['covariate_mean_control'] * 100:.2f}% in control vs {adj['covariate_mean_treated'] * 100:.2f}% "
                    "in treatment: the imbalance in section 4 lines up with the features that predict visits. Which estimate is right depends on "
                    "something the data cannot show. If the features were recorded before assignment, the adjusted estimate corrects a "
                    "randomisation imbalance and is the better one. If any were recorded after assignment (affected by treatment), "
                    "adjusting removes part of the real effect and the unadjusted estimate is right. **Action:** confirm with the data "
                    "owners when the features were captured; until then, report the range "
                    f"{min(adj['diff'], r['diff']) * 100:+.2f} to {max(adj['diff'], r['diff']) * 100:+.2f} pp rather than one number." if moved else
                    (": unchanged, as it should be: same answer, " + ("tighter interval." if vr > 0.02 else "but the features barely predict the metric, so little is gained."))))
    L += ["", "## 6. Who to target (T-learner uplift on visits, 30% hold-out)",
          f"Qini coefficient {qini:.3f}. Targeting the top 30% by predicted uplift captures {top30 / total_inc * 100:.0f}% of the incremental visits.", "",
          "| Decile (1 = highest predicted) | Predicted uplift | Observed uplift |", "| --- | --- | --- |"]
    L += [f"| {int(r['decile'])} | {r['predicted_uplift'] * 100:.2f} pp | {r['observed_uplift'] * 100:.2f} pp |" for r in deciles.to_dict("records")]
    (a.out / "abtest.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
