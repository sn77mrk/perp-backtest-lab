"""Features from top-of-book and aggressive flow. Every feature at time t uses data up to and including t only."""
import numpy as np
import pandas as pd


def ewma(a: np.ndarray, halflife: float) -> np.ndarray:
    alpha = 1 - 0.5 ** (1 / halflife)
    out = np.empty_like(a, dtype=float)
    acc = a[0]
    for i, v in enumerate(a):
        acc = acc + alpha * (v - acc)
        out[i] = acc
    return out


def build_features(book: pd.DataFrame, halflives=(5, 20, 60)) -> pd.DataFrame:
    f = pd.DataFrame(index=book.index)
    tot = (book.buy_vol + book.sell_vol).to_numpy()
    imb = ((book.buy_vol - book.sell_vol) / (book.buy_vol + book.sell_vol)).to_numpy()
    for h in halflives:
        f[f"ofi_{h}"] = ewma(imb, h)                              # flow imbalance, smoothed
    qimb = ((book.bid_sz - book.ask_sz) / (book.bid_sz + book.ask_sz)).to_numpy()
    f["book_imb"] = qimb                                          # queue imbalance at the touch
    micro = (book.ask * book.bid_sz + book.bid * book.ask_sz) / (book.bid_sz + book.ask_sz)
    f["micro_dev_bps"] = (micro / book.mid - 1) * 1e4             # microprice minus mid, bps
    f["spread_bps"] = (book.ask - book.bid) / book.mid * 1e4
    r = np.log(book.mid).diff().fillna(0).to_numpy() * 1e4
    f["vol_60s"] = pd.Series(r, index=book.index).rolling(60, min_periods=10).std().bfill()
    return f


def forward_return_bps(book: pd.DataFrame, horizon: int) -> pd.Series:
    """Target: mid-price return over the NEXT `horizon` seconds, in bps (uses the future; only for training / evaluation)."""
    return (np.log(book.mid).shift(-horizon) - np.log(book.mid)) * 1e4
