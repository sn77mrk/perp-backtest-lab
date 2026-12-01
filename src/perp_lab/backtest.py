"""Event-driven (1 second) backtester for a perpetual future: taker and maker strategies, fees, funding, exact PnL attribution.

Accounting (identity checked by the tests), per step t with fill qty q at price p, position before = pos:
    d(equity) = pos * (mid_t - mid_{t-1})        inventory PnL (price move on the held position)
              + q * (mid_t - p)                  spread / execution PnL (positive when buying below mid or selling above)
              - fee                              exchange fees (negative fee = rebate)
              + funding                          funding paid (-) / received (+)
Signals are computed from data up to t; orders are executed against the quotes of t+1 (one second of latency).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    taker_bps: float = 2.0     # fee on taker notional (assumption: discounted tier; real tiers differ)
    maker_bps: float = 0.0     # negative = rebate


@dataclass
class Result:
    equity: pd.Series                  # cumulative equity (USD), 1-second index
    parts: pd.DataFrame                # per-second PnL components
    fills: pd.DataFrame                # one row per fill
    pos: pd.Series
    meta: dict = field(default_factory=dict)

    def check_identity(self, tol=1e-6) -> float:
        total = self.parts[["inventory", "execution", "fees", "funding"]].sum(axis=1).sum()
        return float(abs(total - (self.equity.iloc[-1] - self.equity.iloc[0])))


def _funding_schedule(book: pd.DataFrame, funding: pd.DataFrame) -> np.ndarray:
    """Funding rate to apply at each second (0 when no funding event)."""
    rates = np.zeros(len(book))
    pos = book.index.searchsorted(funding.index)
    for p, r in zip(pos, funding["rate"].to_numpy()):
        if p < len(book):
            rates[p] = r
    return rates


def _assemble(book, fills, pos, exec_pnl, fees, funding_pnl, meta) -> Result:
    mid = book.mid.to_numpy()
    inv = np.zeros(len(book))
    inv[1:] = pos[:-1] * (mid[1:] - mid[:-1])          # position held over (t-1, t]
    parts = pd.DataFrame({"inventory": inv, "execution": exec_pnl, "fees": -fees, "funding": funding_pnl}, index=book.index)
    equity = parts.sum(axis=1).cumsum()
    return Result(equity, parts, pd.DataFrame(fills, columns=["t", "side", "qty", "price", "mid"]),
                  pd.Series(pos, index=book.index), meta)


def run_taker(book, pred_bps, funding, costs=Costs(), enter_bps=3.0, exit_bps=0.5, qty=0.5, max_hold=120) -> Result:
    """Trade the forecast: go long/short `qty` when |pred| exceeds `enter_bps`, flat when it fades or after `max_hold` s."""
    n = len(book)
    bid, ask, mid = book.bid.to_numpy(), book.ask.to_numpy(), book.mid.to_numpy()
    rates = _funding_schedule(book, funding)
    pos = np.zeros(n); exec_pnl = np.zeros(n); fees = np.zeros(n); fund = np.zeros(n)
    fills = []
    cur, held = 0.0, 0
    for t in range(1, n):
        # position carried into t, funding settles on it
        fund[t] = -pos[t - 1] * mid[t] * rates[t]
        # decision uses signal at t-1; executes at quotes of t (latency = 1 step)
        s = pred_bps[t - 1]
        target = cur
        if cur == 0:
            if s > enter_bps: target = qty
            elif s < -enter_bps: target = -qty
        else:
            held += 1
            if (cur > 0 and s < exit_bps) or (cur < 0 and s > -exit_bps) or held >= max_hold: target = 0.0
        q = target - cur
        if q != 0:
            price = ask[t] if q > 0 else bid[t]
            exec_pnl[t] = q * (mid[t] - price)
            fees[t] = abs(q) * price * costs.taker_bps * 1e-4
            fills.append((t, 1 if q > 0 else -1, abs(q), price, mid[t]))
            cur, held = target, 0
        pos[t] = cur
    return _assemble(book, fills, pos, exec_pnl, fees, fund, {"strategy": "taker", "enter_bps": enter_bps})


def run_maker(book, pred_bps, funding, costs=Costs(), qty=0.1, max_inv=1.0, skew_bps=None) -> Result:
    """Quote both sides at the touch every second (join the back of the queue).
    A quote is filled if the aggressive volume at that side during the next second reaches queue-ahead + our size,
    or if the market moves through our price (adverse selection). `skew_bps` = do not quote the side the forecast
    says is about to be run over (None = always quote both sides)."""
    n = len(book)
    bid, ask, mid = book.bid.to_numpy(), book.ask.to_numpy(), book.mid.to_numpy()
    bsz, asz = book.bid_sz.to_numpy(), book.ask_sz.to_numpy()
    bvol, svol = book.buy_vol.to_numpy(), book.sell_vol.to_numpy()
    rates = _funding_schedule(book, funding)
    pos = np.zeros(n); exec_pnl = np.zeros(n); fees = np.zeros(n); fund = np.zeros(n)
    fills = []
    cur = 0.0
    quoted = 0
    for t in range(1, n):
        fund[t] = -pos[t - 1] * mid[t] * rates[t]
        s = pred_bps[t - 1]
        q_bid = cur + qty <= max_inv and (skew_bps is None or s > -skew_bps)
        q_ask = cur - qty >= -max_inv and (skew_bps is None or s < skew_bps)
        # quotes were placed at t-1 prices; evaluate against flow and prices during t
        if q_bid:
            quoted += 1
            hit = svol[t] >= bsz[t - 1] + qty or bid[t] < bid[t - 1]
            if hit:
                p = bid[t - 1]
                exec_pnl[t] += qty * (mid[t] - p); fees[t] += qty * p * costs.maker_bps * 1e-4
                fills.append((t, 1, qty, p, mid[t])); cur += qty
        if q_ask:
            quoted += 1
            hit = bvol[t] >= asz[t - 1] + qty or ask[t] > ask[t - 1]
            if hit:
                p = ask[t - 1]
                exec_pnl[t] += -qty * (mid[t] - p); fees[t] += qty * p * costs.maker_bps * 1e-4
                fills.append((t, -1, qty, p, mid[t])); cur -= qty
        pos[t] = cur
    r = _assemble(book, fills, pos, exec_pnl, fees, fund, {"strategy": "maker", "quotes": quoted, "skew_bps": skew_bps})
    r.meta["fill_ratio"] = len(fills) / max(quoted, 1)
    return r


def funding_carry(funding: pd.DataFrame, notional: float = 100_000.0, fee_bps: float = 5.0) -> dict:
    """Cash-and-carry: long spot, short perp (delta neutral). Earns the funding rate when it is positive.
    Costs: taker fee on both legs to open and again to close. Basis changes are ignored (assumed hedged)."""
    income = float((funding["rate"] * notional).sum())
    costs = 4 * notional * fee_bps * 1e-4
    days = (funding.index[-1] - funding.index[0]).total_seconds() / 86_400 + funding.index.to_series().diff().median().total_seconds() / 86_400
    return {"funding_income": income, "fees": costs, "net": income - costs, "days": days,
            "annualised_net_pct": (income - costs) / notional * 365 / days * 100}
