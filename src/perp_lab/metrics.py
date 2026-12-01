import numpy as np
import pandas as pd


def summarize(res, freq="1min") -> dict:
    pnl_min = res.parts.sum(axis=1).resample(freq).sum()
    sd = pnl_min.std()
    sharpe = float(pnl_min.mean() / sd * np.sqrt(525_600)) if sd > 0 else 0.0
    eq = res.equity
    dd = float((eq - eq.cummax()).min())
    parts = res.parts.sum()
    fills = res.fills
    out = {
        "total_pnl": float(eq.iloc[-1]), "sharpe_ann": sharpe, "max_drawdown": dd,
        "fills": int(len(fills)), "volume": float(fills["qty"].sum()) if len(fills) else 0.0,
        "inventory_pnl": float(parts["inventory"]), "execution_pnl": float(parts["execution"]),
        "fees": float(parts["fees"]), "funding": float(parts["funding"]),
        "max_abs_pos": float(res.pos.abs().max()),
    }
    if "fill_ratio" in res.meta:
        out["fill_ratio"] = res.meta["fill_ratio"]
    return out


def block_bootstrap_ci(x: pd.Series, block=60, n_boot=1000, seed=0, level=0.95) -> tuple[float, float]:
    """Moving-block bootstrap CI of the mean (keeps autocorrelation inside blocks)."""
    rng = np.random.default_rng(seed)
    a = x.to_numpy()
    n = len(a)
    nb = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        means[i] = np.concatenate([a[s:s + block] for s in starts])[:n].mean()
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
