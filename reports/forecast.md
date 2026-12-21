# Case 2: 7-day forecast of daily NYC yellow-taxi trips

Data: 2023-01-01 to 2026-10-31 (1400 days, mean 118,858 trips/day; 10 incomplete days excluded, e.g. months whose file was missing). Rolling-origin backtest: 26 weekly origins, each forecasting the next 7 days from data before it.

| Model | MAE | RMSE | MAPE | sMAPE | MASE | Bias |
| --- | --- | --- | --- | --- | --- | --- |
| gbm | 8,178 | 10,562 | 6.8% | 6.6% | 0.71 | +3,526 |
| ets | 10,266 | 14,078 | 8.4% | 8.4% | 0.89 | -780 |
| seasonal_naive | 11,040 | 15,002 | 9.2% | 9.1% | 0.95 | -582 |

80% prediction intervals (from earlier errors only): actual coverage 75% over 126 days, mean width ±9.4%.

For comparison, a shuffled 5-fold split with a 1-day lag (the leaky way) reports MAE 6,106 vs 8,178 for the honest 7-day-ahead backtest: it looks better than any real forecast can be. See review/02.
