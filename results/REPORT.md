# Experiment report (synthetic data, 4.0 days, seed 7)

Forecast of the 30 s forward mid-price return, fitted on the first 40% of the data.

| | IC | R² | n |
|---|---|---|---|
| train | 0.099 | 0.0097 | 138240 |
| test | 0.068 | 0.0037 | 207330 |

## Strategies on the test period (USD)

| strategy | total PnL | inventory | execution | fees | funding | fills | 95% CI mean PnL/min |
|---|---|---|---|---|---|---|---|
| taker_forecast (2 bps taker fee) | -2251 | 1377 | -41 | -3594 | 7 | 1119 | [-0.80, -0.49] |
| taker_forecast (0 fee, upper bound) | 1343 | 1377 | -41 | 0 | 7 | 1119 | [0.26, 0.52] |
| maker_both_sides (0 bps) | -36659 | -3873 | -32747 | 0 | -39 | 217700 | [-11.28, -9.90] |
| maker_with_forecast_skew (0 bps) | -24935 | 2719 | -27686 | 0 | 32 | 173110 | [-7.94, -6.46] |

## Maker fee sweep (forecast-skewed quoting)

| maker fee (bps, negative = rebate) | total PnL |
|---|---|
| -1.5 | 58477 |
| -1.0 | 30673 |
| -0.75 | 16771 |
| -0.5 | 2869 |
| -0.25 | -11033 |
| 0.0 | -24935 |
| 0.5 | -52739 |

## Funding carry (cash-and-carry, synthetic funding, 365 days)

Net 12660 USD on 100 000 USD notional = 12.7% per year after opening/closing fees.

