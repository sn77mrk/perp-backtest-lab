"""End-to-end experiment: simulate -> features -> fit on the first 40% -> backtest on the remaining 60% -> report."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import Costs, funding_carry, run_maker, run_taker
from .features import build_features, forward_return_bps
from .metrics import block_bootstrap_ci, summarize
from .model import evaluate, fit_ols, time_split
from .synth import SynthConfig, simulate, simulate_funding

HORIZON = 30
FEATURES = ["ofi_5", "ofi_20", "ofi_60", "book_imb", "micro_dev_bps"]


def run(days=2.0, seed=7, out_dir: str | None = None) -> dict:
    book, funding = simulate(SynthConfig(days=days, seed=seed))
    X = build_features(book)
    y = forward_return_bps(book, HORIZON)
    tr, te = time_split(len(book), 0.4)
    model = fit_ols(X.iloc[tr], y.iloc[tr], FEATURES)
    ev_in, ev_out = evaluate(model, X.iloc[tr], y.iloc[tr]), evaluate(model, X.iloc[te], y.iloc[te])
    pred = pd.Series(model.predict(X), index=book.index)
    tb, tf, tp = book.iloc[te], funding[funding.index >= book.index[te.start]], pred.iloc[te].to_numpy()
    # thresholds come from the TRAINING period only (no peeking at the test set)
    abs_train = pred.iloc[tr].abs()
    enter, skew = float(abs_train.quantile(0.95)), float(abs_train.quantile(0.7))

    report = {"config": {"days": days, "seed": seed, "horizon_s": HORIZON, "train_frac": 0.4, "enter_bps": enter, "skew_bps": skew},
              "model": {"in_sample": ev_in, "out_of_sample": ev_out,
                        "coef": dict(zip(model.columns, map(float, model.coef)))},
              "strategies": {}, "fee_sweep": []}

    def add(name, res):
        s = summarize(res)
        s["identity_error_usd"] = res.check_identity()
        pm = res.parts.sum(axis=1).resample("1min").sum()
        s["ci95_mean_pnl_per_min"] = block_bootstrap_ci(pm)
        report["strategies"][name] = s
        return res

    add("taker_forecast (2 bps taker fee)", run_taker(tb, tp, tf, Costs(taker_bps=2.0), enter_bps=enter, exit_bps=enter / 4))
    add("taker_forecast (0 fee, upper bound)", run_taker(tb, tp, tf, Costs(taker_bps=0.0), enter_bps=enter, exit_bps=enter / 4))
    add("maker_both_sides (0 bps)", run_maker(tb, tp, tf, Costs(maker_bps=0.0)))
    add("maker_with_forecast_skew (0 bps)", run_maker(tb, tp, tf, Costs(maker_bps=0.0), skew_bps=skew))

    for fee in (-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.5):   # fee breakeven for the maker strategy with skew
        r = run_maker(tb, tp, tf, Costs(maker_bps=fee), skew_bps=skew)
        report["fee_sweep"].append({"maker_fee_bps": fee, "total_pnl": float(r.equity.iloc[-1])})

    report["funding_carry"] = funding_carry(funding)
    report["funding_carry_365d"] = funding_carry(simulate_funding(365, seed + 4))
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def multi_seed(seeds=(7, 8, 9), days=2.0) -> list:
    """Same experiment on independent synthetic markets: is the conclusion stable or a lucky seed?"""
    rows = []
    for sd in seeds:
        r = run(days, sd)
        row = {"seed": sd, "ic_oos": r["model"]["out_of_sample"]["ic"]}
        for name, v in r["strategies"].items():
            row[name] = v["total_pnl"]
        row["maker_breakeven_rebate_bps"] = _breakeven(r["fee_sweep"])
        rows.append(row)
    return rows


def _breakeven(sweep) -> float:
    pts = sorted((x["maker_fee_bps"], x["total_pnl"]) for x in sweep)
    for (f0, p0), (f1, p1) in zip(pts, pts[1:]):
        if (p0 - 0) * (p1 - 0) <= 0 and p1 != p0:
            return f0 + (0 - p0) * (f1 - f0) / (p1 - p0)
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="*", help="run several seeds and print a comparison table instead")
    a = ap.parse_args()
    if a.seeds:
        rows = multi_seed(tuple(a.seeds), a.days)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "multi_seed.json").write_text(json.dumps(rows, indent=2, default=float))
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        return
    rep = run(a.days, a.seed, a.out)
    print(json.dumps(rep, indent=2, default=float))


if __name__ == "__main__":
    main()
