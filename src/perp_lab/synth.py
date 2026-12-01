"""Synthetic perpetual-futures market data with the same fields as public exchange feeds.

Columns of the 1-second frame (what a bookTicker + aggTrades aggregation gives you):
  mid        mid price                       bid, ask         best quotes (tick-aligned)
  bid_sz, ask_sz   size at the best quotes   buy_vol, sell_vol   aggressive volume in the second
Funding: one row per 8 hours (funding rate as a fraction of notional, paid by longs to shorts when positive).

THE EDGE IS BUILT IN. Returns react to the previous second's signed flow (kappa), so the data is meant to
exercise research machinery (features -> model -> backtest -> accounting), not to say anything about real markets.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TICK = 0.1


@dataclass(frozen=True)
class SynthConfig:
    days: float = 2.0
    seed: int = 7
    start_price: float = 30_000.0
    vol_bps_per_sec: float = 0.8      # base diffusion, basis points per sqrt(second)
    kappa_bps: float = 0.04           # price impact of signed flow imbalance, bps per unit imbalance per second
    flow_persistence: float = 0.985   # AR(1) of latent buy/sell pressure (long-lived order flow)
    mean_vol: float = 1.2             # BTC of aggressive volume per side per second
    funding_period_s: int = 8 * 3600


def simulate(cfg: SynthConfig = SynthConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    n = int(cfg.days * 86_400)

    # latent order-flow pressure z (persistent), and stochastic volatility regime x (slow OU in log-vol)
    z = np.zeros(n)
    x = np.zeros(n)
    eps_z = rng.normal(0, 0.35, n)
    eps_x = rng.normal(0, 0.02, n)
    for t in range(1, n):
        z[t] = cfg.flow_persistence * z[t - 1] + eps_z[t]
        x[t] = 0.9995 * x[t - 1] + eps_x[t]
    z /= max(z.std(), 1e-9)                      # unit variance pressure
    vol_mult = np.exp(0.5 * x)

    base = cfg.mean_vol * np.exp(rng.normal(0, 0.35, n))   # total activity this second
    buy_vol = base * np.exp(0.6 * z + rng.normal(0, 0.25, n))
    sell_vol = base * np.exp(-0.6 * z + rng.normal(0, 0.25, n))
    imb = (buy_vol - sell_vol) / (buy_vol + sell_vol)

    ret_bps = np.zeros(n)
    ret_bps[1:] = cfg.kappa_bps * imb[:-1] + cfg.vol_bps_per_sec * vol_mult[1:] * rng.normal(0, 1, n - 1)
    mid = cfg.start_price * np.exp(np.cumsum(ret_bps) * 1e-4)

    spread_ticks = 1 + rng.poisson(0.35 + 0.6 * (vol_mult - 1).clip(0), n)
    bid = np.floor((mid - spread_ticks * TICK / 2) / TICK) * TICK
    ask = bid + spread_ticks * TICK
    bid_sz = 2.5 * np.exp(rng.normal(0, 0.5, n))
    ask_sz = 2.5 * np.exp(rng.normal(0, 0.5, n))

    idx = pd.date_range("2026-01-01", periods=n, freq="s")
    book = pd.DataFrame(
        {"mid": (bid + ask) / 2, "bid": bid, "ask": ask, "bid_sz": bid_sz, "ask_sz": ask_sz,
         "buy_vol": buy_vol, "sell_vol": sell_vol}, index=idx)

    k = int(np.ceil(n / cfg.funding_period_s))
    funding = make_funding(rng, k, idx[0], cfg.funding_period_s)
    return book, funding


def make_funding(rng, k: int, start, period_s: int = 8 * 3600) -> pd.DataFrame:
    """Funding rates: the premium index mean-reverts (AR(1)); rate = clamp(interest 1 bp + premium) per 8h period."""
    prem = np.zeros(k)
    for i in range(1, k):
        prem[i] = 0.8 * prem[i - 1] + rng.normal(0, 2e-4)
    rate = np.clip(1e-4 + prem, -0.0075, 0.0075)   # 1 bp per 8h base rate, as on large exchanges
    idx = pd.date_range(start, periods=k, freq=f"{period_s}s") + pd.Timedelta(period_s, unit="s")
    return pd.DataFrame({"rate": rate}, index=idx)


def simulate_funding(days: float = 365.0, seed: int = 11) -> pd.DataFrame:
    """Funding only (cheap): for long-horizon carry statistics without simulating every second."""
    return make_funding(np.random.default_rng(seed), int(days * 3), pd.Timestamp("2026-01-01"))
