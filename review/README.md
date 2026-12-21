# Review casebook: how analyses go wrong

Each case: the flawed claim, what is wrong, and the corrected statement. Numbers come from this repo's runs.

## 01. Stopping an A/B test the first day it looks significant
**Flawed:** "We checked daily and stopped when p < 0.05." **Problem:** in 2,000 simulated A/A tests (no real effect), checking daily for 28 days and stopping at the first p < 0.05 declared a winner 28% of the time, versus 5% when checked once at the planned end. **Correct:** fix the sample size in advance (see the sample-size table in Case 1), or use a sequential test designed for repeated looks.

## 02. Sample-ratio check against the wrong design
**Flawed:** "Sample ratio mismatch (p < 0.001), the test is broken." **Problem:** the test was designed 85/15, not 50/50. Against the real design the split is fine (p = 1). **Correct:** always test the observed split against the planned allocation; a genuine mismatch (p < 0.001) means the effect estimate cannot be trusted.

## 03. Relative lift without the base rate or the interval
**Flawed:** "Treatment raised conversion by 59%." **Problem:** the absolute change is +0.115 percentage points on a 0.194% base, and the relative lift's 95% interval is +54% to +65%. **Correct:** report absolute and relative effects, both with intervals. (Visits: +1.03 pp, +27%.)

## 04. Forecast accuracy from a shuffled split
**Flawed:** "Cross-validated MAE is 6,106 trips/day." **Problem:** shuffling days lets the model train on the days around each test day and use yesterday's value, which does not exist 7 days ahead. The rolling-origin backtest, which only uses past data, gives MAE 8,178 — the shuffled number was flattering. **Correct:** evaluate forecasts with a time-ordered backtest at the horizon you will use.

## 05. Choosing a forecast without a naive baseline
**Flawed:** "The model's MAPE is 6.8%, so it is accurate." **Problem:** accuracy means nothing without a baseline: 'same day last week' already gets 9.2%. MASE (error relative to that baseline) is 0.71 for gradient boosting and 0.89 for exponential smoothing. **Correct:** report error relative to a naive forecast, and prefer the simpler model when the gain is small. MAPE also explodes on low-volume series (division by small actuals), so use MAE/MASE for those.

## 06. Attributing a before/after change to a policy
**Flawed:** "Pickups in the zone changed +3.1% after the charge started." **Problem:** the 90 days before (autumn) and after (winter) differ for reasons that have nothing to do with the policy. A year-over-year comparison (+15.3%) still includes the citywide trend. **Correct:** compare with a group the policy did not target, and check the design: a plain difference-in-differences gave -4.1% but failed its placebo tests (the zone-vs-rest gap is seasonal); the seasonal design, validated on a placebo year, gives -1.8% (95% CI -3.7% to +0.2%) after removing a pre-existing -2.4% trend.

## 07. Confidence intervals that ignore autocorrelation
**Flawed:** an interval from plain OLS on daily data (SE 0.0065). **Problem:** consecutive days are correlated, so the data can hold less independent information than the row count suggests. **Correct:** Newey-West (HAC) SE 0.0134, wider, as expected, or aggregate to weeks.

## 09. "Balanced" by the rule of thumb
**Flawed:** "Largest standardised difference is 0.050, under 0.1, so the arms are balanced." **Problem:** the 0.1 rule ignores sample size. At this size chance alone gives about 0.002, so 0.050 is a real difference (z = 26). It mattered: variance reduction with a covariate built from these features moved the visit estimate from +1.10 to +0.68 pp, which a valid adjustment never does. **Correct:** test balance against chance as well as against a rule of thumb, find out when features were recorded, and report the range until that is settled.

## 08. Calling a model comparison an A/B test
**Flawed:** "We A/B tested two models offline and B won." **Problem:** an offline comparison on the same historical data measures predictive accuracy, not the causal effect of deploying a model on users. **Correct:** call it a backtest or offline evaluation; an A/B test randomises users (or time slots) between variants in production and measures a business outcome.
