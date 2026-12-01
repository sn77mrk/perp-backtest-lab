import numpy as np
import pandas as pd
import pytest

from perp_lab.backtest import Costs, funding_carry, run_maker, run_taker
from perp_lab.features import build_features, ewma, forward_return_bps
from perp_lab.metrics import block_bootstrap_ci, summarize
from perp_lab.model import evaluate, fit_ols, time_split
from perp_lab.synth import SynthConfig, TICK, simulate, simulate_funding


@pytest.fixture(scope="module")
def market():
    return simulate(SynthConfig(days=0.25, seed=3))   # 6 hours, enough for every code path


# ---------- synthetic data ----------
def test_quotes_are_tick_aligned_and_never_crossed(market):
    book, _ = market
    assert (book.ask > book.bid).all()
    assert np.allclose((book.bid / TICK).round() * TICK, book.bid, atol=1e-6)
    assert ((book.ask - book.bid) / TICK).round().min() >= 1


def test_simulation_is_deterministic_per_seed():
    a, _ = simulate(SynthConfig(days=0.05, seed=5))
    b, _ = simulate(SynthConfig(days=0.05, seed=5))
    c, _ = simulate(SynthConfig(days=0.05, seed=6))
    pd.testing.assert_frame_equal(a, b)
    assert not a.mid.equals(c.mid)


def test_funding_rates_are_bounded_and_every_8_hours(market):
    _, f = market
    assert f.rate.abs().max() <= 0.0075
    assert (f.index.to_series().diff().dropna() == pd.Timedelta(8, unit='h')).all()


# ---------- features: no look-ahead ----------
def test_features_do_not_use_the_future(market):
    book, _ = market
    full = build_features(book)
    cut = 5000
    part = build_features(book.iloc[:cut])
    # features at time t computed on a truncated history must equal those computed on the full history
    for col in ["ofi_5", "ofi_20", "ofi_60", "book_imb", "micro_dev_bps", "spread_bps"]:
        np.testing.assert_allclose(full[col].iloc[:cut].to_numpy(), part[col].to_numpy(), rtol=1e-9, atol=1e-9)


def test_ewma_matches_pandas():
    x = np.random.default_rng(0).normal(size=500)
    mine = ewma(x, 10)
    ref = pd.Series(x).ewm(halflife=10, adjust=False).mean().to_numpy()
    np.testing.assert_allclose(mine, ref, atol=1e-10)


def test_forward_return_uses_only_target_horizon(market):
    book, _ = market
    y = forward_return_bps(book, 30)
    t = 100
    expected = (np.log(book.mid.iloc[t + 30]) - np.log(book.mid.iloc[t])) * 1e4
    assert y.iloc[t] == pytest.approx(expected)
    assert y.iloc[-30:].isna().all()


# ---------- model ----------
def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(5000, 2)), columns=["a", "b"])
    y = pd.Series(2.0 * X.a - 0.5 * X.b + 1.0 + rng.normal(0, 0.1, 5000))
    m = fit_ols(X, y, ["a", "b"])
    assert m.coef == pytest.approx([2.0, -0.5], abs=0.02)
    assert m.intercept == pytest.approx(1.0, abs=0.02)
    assert evaluate(m, X, y)["r2_oos"] > 0.95


def test_time_split_is_chronological():
    tr, te = time_split(1000, 0.4)
    assert (tr.start, tr.stop, te.start, te.stop) == (0, 400, 400, 1000)


# ---------- backtest accounting ----------
def _pred(book):
    return pd.Series(0.0, index=book.index).to_numpy()


def test_pnl_identity_holds_for_taker_and_maker(market):
    book, funding = market
    X = build_features(book)
    pred = (X.ofi_20 * 3).to_numpy()
    for res in (run_taker(book, pred, funding, Costs(taker_bps=2.0), enter_bps=0.5, exit_bps=0.1),
                run_maker(book, pred, funding, Costs(maker_bps=-0.2), skew_bps=0.3)):
        assert len(res.fills) > 0
        assert res.check_identity() < 1e-6      # equity change == inventory + execution + fees + funding


def test_taker_buy_pays_the_ask_and_the_fee():
    idx = pd.date_range("2026-01-01", periods=5, freq="s")
    book = pd.DataFrame({"mid": 100.0, "bid": 99.95, "ask": 100.05, "bid_sz": 5.0, "ask_sz": 5.0, "buy_vol": 1.0, "sell_vol": 1.0}, index=idx)
    funding = pd.DataFrame({"rate": [0.0]}, index=[idx[-1] + pd.Timedelta(8, unit='h')])
    pred = np.array([0, 10, 0, 0, 0], dtype=float)          # strong buy signal at t=1 -> executes at t=2
    res = run_taker(book, pred, funding, Costs(taker_bps=10.0), enter_bps=1.0, exit_bps=0.5, qty=1.0, max_hold=1)
    buy = res.fills.iloc[0]
    assert (buy.t, buy.side, buy.price) == (2, 1, 100.05)    # one second latency, crosses the spread
    assert res.parts.execution.sum() == pytest.approx(-0.05 + -0.05)   # buy at ask and sell at bid: 2 half-spreads
    assert res.parts.fees.sum() == pytest.approx(-(100.05 + 99.95) * 10e-4)


def test_funding_sign_longs_pay_when_rate_is_positive():
    idx = pd.date_range("2026-01-01", periods=10, freq="s")
    book = pd.DataFrame({"mid": 100.0, "bid": 99.95, "ask": 100.05, "bid_sz": 5.0, "ask_sz": 5.0, "buy_vol": 1.0, "sell_vol": 1.0}, index=idx)
    funding = pd.DataFrame({"rate": [0.01]}, index=[idx[6]])
    pred = np.full(10, 10.0)                                  # long from the start, never exits
    res = run_taker(book, pred, funding, Costs(0.0), enter_bps=1.0, exit_bps=-100, qty=1.0, max_hold=10**6)
    assert res.parts.funding.sum() == pytest.approx(-1.0 * 100.0 * 0.01)   # long 1 @ 100, rate 1% -> pays 1.0


def test_maker_inventory_limit_is_respected(market):
    book, funding = market
    res = run_maker(book, np.zeros(len(book)), funding, Costs(0.0), qty=0.1, max_inv=0.5)
    assert res.pos.abs().max() <= 0.5 + 1e-9


def test_no_fills_without_signal_for_taker(market):
    book, funding = market
    res = run_taker(book, np.zeros(len(book)), funding, Costs(2.0), enter_bps=1.0)
    assert len(res.fills) == 0 and res.equity.iloc[-1] == 0


def test_higher_taker_fee_never_improves_pnl(market):
    book, funding = market
    pred = (build_features(book).ofi_20 * 3).to_numpy()
    pnl = [run_taker(book, pred, funding, Costs(f), enter_bps=0.5, exit_bps=0.1).equity.iloc[-1] for f in (0, 1, 2, 4)]
    assert pnl == sorted(pnl, reverse=True)


def test_maker_rebate_improves_pnl_by_notional_times_rate(market):
    book, funding = market
    p0 = run_maker(book, np.zeros(len(book)), funding, Costs(maker_bps=0.0))
    p1 = run_maker(book, np.zeros(len(book)), funding, Costs(maker_bps=-1.0))
    notional = (p0.fills.qty * p0.fills.price).sum()
    assert p1.equity.iloc[-1] - p0.equity.iloc[-1] == pytest.approx(notional * 1e-4, rel=1e-9)


# ---------- carry and metrics ----------
def test_funding_carry_arithmetic():
    f = pd.DataFrame({"rate": [0.0001] * 3}, index=pd.date_range("2026-01-01 08:00", periods=3, freq="8h"))
    c = funding_carry(f, notional=100_000, fee_bps=5)
    assert c["funding_income"] == pytest.approx(30.0)
    assert c["fees"] == pytest.approx(4 * 100_000 * 5e-4)
    assert c["net"] == pytest.approx(30.0 - 200.0)


def test_long_run_carry_is_roughly_the_base_rate():
    # 1 bp per 8h is ~11% a year; a single year is noisy (premium is autocorrelated), so average 30 independent years
    ys = [funding_carry(simulate_funding(365, seed=s), fee_bps=5)["annualised_net_pct"] for s in range(30)]
    assert 8 < np.mean(ys) < 13


def test_block_bootstrap_covers_the_true_mean():
    x = pd.Series(np.random.default_rng(0).normal(0.5, 1.0, 3000))
    lo, hi = block_bootstrap_ci(x, block=30, n_boot=300)
    assert lo < x.mean() < hi and hi - lo < 0.2


def test_summarize_reports_parts_that_add_up(market):
    book, funding = market
    pred = (build_features(book).ofi_20 * 3).to_numpy()
    res = run_taker(book, pred, funding, Costs(1.0), enter_bps=0.5, exit_bps=0.1)
    s = summarize(res)
    assert s["total_pnl"] == pytest.approx(s["inventory_pnl"] + s["execution_pnl"] + s["fees"] + s["funding"])
