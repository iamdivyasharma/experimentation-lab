# Case 1: incrementality test readout (Criteo)

Users: 2,096,937 control, 11,882,655 treated.

## 1. Sample ratio check
Observed treated share 0.8500 vs designed 0.85: chi-square p = 0.999. (Testing against 50/50 by mistake would give p = 0 and a false alarm.)

## 2. Effect
| Metric | Control | Treated | Absolute diff (95% CI) | Relative lift (95% CI) | p |
| --- | --- | --- | --- | --- | --- |
| visit | 3.820% | 4.854% | +1.034 pp (+1.006, +1.063) | +27.1% (+26.2%, +28.0%) | 0 |
| conversion | 0.194% | 0.309% | +0.115 pp (+0.108, +0.122) | +59.4% (+54.4%, +64.7%) | 7.3e-179 |

## 3. How big a test would a smaller effect need? (conversion, 85/15 split, 80% power)
| Relative lift to detect | Users needed |
| --- | --- |
| 2% | 80,286,000 |
| 5% | 13,088,020 |
| 10% | 3,372,634 |
| 20% | 893,207 |

## 4. Covariate balance (2,000,000-user sample)
A classifier predicting treatment from the 12 user features reaches AUC 0.510 out of fold (0.5 = arms indistinguishable). Largest standardised mean differences: f3 0.050, f6 0.042, f5 0.030.
Small by the usual 0.1 rule, but **far beyond chance at this size** (chance alone gives about 0.002; largest z = 26, AUC z = 17). The arms are not exchangeable on these features. Harmless for the headline only if the features are unrelated to the outcome, which section 5 tests.

## 5. Variance reduction (CUPAC, 2,000,000-user sample)
visit: standard error 0.0385 pp → 0.0322 pp (33% of variance removed, equivalent to 1.5x the users). Estimate +1.103 pp unadjusted vs +0.678 pp adjusted: **the adjustment moved the estimate by more than 2 standard errors.** The covariate (a model's prediction of visits from the features) averages 4.35% in control vs 4.77% in treatment: the imbalance in section 4 lines up with the features that predict visits. Which estimate is right depends on something the data cannot show. If the features were recorded before assignment, the adjusted estimate corrects a randomisation imbalance and is the better one. If any were recorded after assignment (affected by treatment), adjusting removes part of the real effect and the unadjusted estimate is right. **Action:** confirm with the data owners when the features were captured; until then, report the range +0.68 to +1.10 pp rather than one number.

## 6. Who to target (T-learner uplift on visits, 30% hold-out)
Qini coefficient 0.305. Targeting the top 30% by predicted uplift captures 81% of the incremental visits.

| Decile (1 = highest predicted) | Predicted uplift | Observed uplift |
| --- | --- | --- |
| 1 | 7.61 pp | 6.65 pp |
| 2 | 1.15 pp | 0.72 pp |
| 3 | 0.24 pp | 0.14 pp |
| 4 | 0.07 pp | 0.17 pp |
| 5 | 0.02 pp | 0.15 pp |
| 6 | 0.00 pp | 0.04 pp |
| 7 | -0.01 pp | 0.05 pp |
| 8 | -0.03 pp | 0.01 pp |
| 9 | -0.06 pp | 0.06 pp |
| 10 | -1.26 pp | 0.91 pp |
