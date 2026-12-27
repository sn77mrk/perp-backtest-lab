# perp-backtest-lab

[![ci](https://github.com/sn77mrk/perp-backtest-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/perp-backtest-lab/actions/workflows/ci.yml)

Market-microstructure research and backtesting toolkit for **perpetual futures** (crypto-style order book, aggressive flow and
8-hour funding), written in Python with NumPy and pandas. It covers the full loop a quant research task needs:
data -> features -> forecast with a proper train/test split -> event-driven backtest with fees, funding and queue-based
fills -> exact PnL attribution -> uncertainty estimates -> a clear answer about what survives costs.

> **All data is synthetic.** The simulator produces the same fields as public exchange feeds (best bid/ask and sizes,
> aggressive buy/sell volume per second, funding rate per 8 h), but the price process is mine and the order-flow edge is
> built in. The results below show that the *machinery* works and how costs, adverse selection and funding interact.
> They say nothing about real-market profitability. A loader for real exchange files is not included.

## What is inside

| Module | What it does |
|---|---|
| `synth.py` | 1-second book + flow simulator (persistent order flow, stochastic volatility regime, tick-aligned quotes, 1-3 tick spreads); funding simulator (AR(1) premium, 1 bp base rate, +-0.75% clamp) |
| `features.py` | flow imbalance at several half-lives, queue imbalance, microprice deviation, spread, rolling volatility; every feature uses data up to `t` only (test proves it) |
| `model.py` | ridge-stabilised OLS, chronological split, out-of-sample R² and information coefficient |
| `backtest.py` | 1-second event-driven backtester: **taker** strategy (cross the spread, 1 s latency) and **maker** strategy (join the queue, fills by queue consumption or when price trades through = adverse selection); funding settlement; fees/rebates; cash-and-carry |
| `metrics.py` | PnL components, drawdown, annualised Sharpe (from 1-minute PnL, only comparable between strategies of one run), moving-block bootstrap CI |
| `run_experiment.py` | the experiment: thresholds are taken from the *training* period only; fee sweep; multi-seed check |

PnL attribution is exact, and a test checks the identity on every strategy:

```
d(equity) = pos * (mid_t - mid_{t-1})     inventory PnL
          + q * (mid_t - fill_price)       execution / spread PnL
          - fee + funding
```

## Run

```bash
bash scripts/run_all.sh     # install, 19 tests, experiments, results/REPORT.md  (about 30 s)
python -m perp_lab.run_experiment --days 4 --seed 7 --out results
python -m perp_lab.run_experiment --days 2 --seeds 7 8 9 11        # robustness table
```

## Results (4 days, seed 7; first 40% train, last 60% test)

Forecast of the 30-second forward return: **IC 0.068 and R² 0.37% out of sample** (0.099 / 0.97% in sample). A small but real signal,
as in real markets.

| Strategy (test period, USD) | total PnL | inventory | execution | fees | fills |
|---|---|---|---|---|---|
| Taker on forecast, 2 bps fee | **-2 251** | +1 377 | -41 | -3 594 | 1 119 |
| Taker on forecast, 0 fee | +1 343 | +1 377 | -41 | 0 | 1 119 |
| Maker, quote both sides, 0 bps | -36 659 | -3 873 | -32 747 | 0 | 217 700 |
| Maker, skewed by forecast, 0 bps | -24 935 | +2 719 | -27 686 | 0 | 173 110 |

What the numbers say (on this synthetic market):

* The signal has gross value (+1 377 inventory PnL) but **taker fees above ~0.75 bps eat all of it** (linear interpolation between the 0 and 2 bps runs).
* Quoting at the touch on every tick **loses to adverse selection** (execution PnL -32.7k): fills happen disproportionately when price is about to move through the quote.
  Skewing quotes with the forecast reduces the loss by a third but does not remove it.
* The skewed maker strategy breaks even only with a **rebate of about 0.4-0.5 bps** (sweep: -0.5 bps -> +2 869; -0.25 -> -11 033; 0 -> -24 935). On four 2-day runs with other seeds the break-even rebate is 0.41-0.47 bps.
* Cash-and-carry on synthetic funding (1 bp per 8 h base rate): **12.7% per year net of fees** on 365 simulated days. A single year is noisy: funding premium is autocorrelated.

Robustness (2 days, four independent seeds, test-period PnL in USD):

| seed | OOS IC | taker 2 bps | taker 0 bps | maker both sides | maker + skew | maker break-even rebate (bps) |
|---|---|---|---|---|---|---|
| 7 | 0.08 | -421 | +510 | -16 544 | -10 269 | -0.42 |
| 8 | 0.08 | -688 | +627 | -16 417 | -10 605 | -0.41 |
| 9 | 0.10 | -1 060 | +896 | -20 242 | -12 414 | -0.47 |
| 11 | 0.09 | -1 164 | +684 | -19 015 | -11 599 | -0.45 |

Full tables: `results/REPORT.md`, `results/report.json`, `results/multi_seed.json`.

## Limitations (honest list)

* Synthetic world with a built-in edge; the signal strength was tuned to a realistic-looking IC, not calibrated to any exchange.
* Maker fill model is a one-second queue approximation: we re-join the back of the queue every second (pessimistic for queue priority), no cancel latency, no partial fills, no own-order market impact.
* One instrument, fixed order sizes, no margin / liquidation model, no borrow for the spot leg of the carry, basis risk ignored.
* Sharpe is annualised from 1-minute PnL over a few days: use it to rank strategies within one run, not as a performance claim.
* Fee levels (2 bps taker, 0 bps maker) are assumptions; the fee sweeps are there so you can read off other tiers.
* No real data loader (Binance/Bybit CSV schemas are similar to the simulator's columns, but that adapter is not written).
