"""Linear return forecaster with an honest train / test split (no shuffling, no look-ahead)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LinearModel:
    columns: list
    coef: np.ndarray
    intercept: float

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.columns].to_numpy() @ self.coef + self.intercept


def fit_ols(X: pd.DataFrame, y: pd.Series, columns, ridge: float = 1e-6) -> LinearModel:
    m = y.notna()
    A = X.loc[m, columns].to_numpy()
    mu, sd = A.mean(0), A.std(0) + 1e-12
    Z = (A - mu) / sd
    yy = y[m].to_numpy()
    w = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (yy - yy.mean()))
    coef = w / sd
    return LinearModel(list(columns), coef, float(yy.mean() - mu @ coef))


def evaluate(model: LinearModel, X: pd.DataFrame, y: pd.Series) -> dict:
    m = y.notna()
    pred = model.predict(X.loc[m])
    yy = y[m].to_numpy()
    ss_res, ss_tot = ((yy - pred) ** 2).sum(), ((yy - yy.mean()) ** 2).sum()
    ic = float(np.corrcoef(pred, yy)[0, 1])
    return {"r2_oos": float(1 - ss_res / ss_tot), "ic": ic, "n": int(m.sum())}


def time_split(n: int, train_frac: float = 0.4) -> tuple[slice, slice]:
    cut = int(n * train_frac)
    return slice(0, cut), slice(cut, n)
