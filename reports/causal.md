# Case 3: effect of the congestion charge on taxi pickups inside the zone

Policy start 2025-01-05. Treated: pickups in the 44 zones where most 2025 trips paid the congestion fee (found in the data, e.g. West Village, Union Sq, SoHo, Greenwich Village South). Comparison: pickups elsewhere in Manhattan. Data 2024-01-01 to 2025-12-30.

## Main result: seasonal difference-in-differences
Each day's zone-vs-rest gap is compared with the same weekday 52 weeks earlier, so the gap's own yearly cycle cancels. The year before the policy (2024 vs 2023) is the placebo: it should show no change.

- **Effect: -1.8%** pickups inside the zone relative to the rest of Manhattan (95% CI -3.7% to +0.2%, p = 0.079), net of the year-before trend.
- Placebo year (2024 vs 2023): -2.4% (95% CI -3.7% to -1.1%), not zero: a trend was already under way, which the effect above nets out.
- Year-over-year change in the gap after the policy, without the trend adjustment: -4.1%.

## First attempt: plain difference-in-differences (2024 baseline)

Estimate -4.1% (95% CI -6.6% to -1.5%, p = 0.0018). Its checks fail (placebo dates or pre-trend show 'effects' where there was no policy), so it is not the answer.

| Check | Result | Reading |
| --- | --- | --- |
| Pre-period trend in the gap | +0.58% per 30 days (p = 0.015) | parallel trends questionable: interpret with care |
| Placebo policy on 2024-04-01 | +5.8% (p = 0.0022) | should be near zero |
| Placebo policy on 2024-07-01 | +6.2% (p = 0.00069) | should be near zero |
| Placebo policy on 2024-10-01 | -2.2% (p = 0.2) | should be near zero |
| Standard error: naive OLS vs Newey-West | 0.0065 vs 0.0134 | naive errors too small: daily gaps are autocorrelated |

**Two tempting but wrong answers** (see review/03):
- Before/after on the zone alone (90 days each side): +3.1%. Mixes the policy with winter seasonality.
- Year over year for the zone alone (Q1 2025 vs Q1 2024): +15.3%. Mixes the policy with the citywide trend.

## Month by month: gap vs the same month a year earlier

| Month | Change in zone-vs-rest gap |
| --- | --- |
| 2024-01 | -0.9% |
| 2024-02 | -1.7% |
| 2024-03 | -0.9% |
| 2024-04 | -5.4% |
| 2024-05 | -5.0% |
| 2024-06 | -0.8% |
| 2024-07 | -3.4% |
| 2024-08 | -2.5% |
| 2024-09 | +1.8% |
| 2024-10 | -4.1% |
| 2024-11 | -5.9% |
| 2024-12 | -0.4% |
| 2025-01 | +2.1% |
| 2025-02 | -1.4% |
| 2025-03 | -0.8% |
| 2025-04 | +0.2% |
| 2025-05 | -2.3% |
| 2025-06 | -5.6% |
| 2025-07 | -6.7% |
| 2025-08 | -6.2% |
| 2025-09 | -4.3% |
| 2025-10 | -4.4% |
| 2025-11 | -5.7% |
| 2025-12 | -11.2% |
