"""
Market-data forecasting models + expanding-window (walk-forward) validation.

Models (all predict r(t+1), the next-day return):
  Naive      random walk: tomorrow's price = today's price  (r = 0)
  HistMean   historical average return of the training window (drift benchmark)
  AR         autoregressive model, lag order chosen by BIC INSIDE the training window
  Ridge      regularised linear regression on all engineered features
  RandomForest, GradientBoost  nonlinear ensembles on the same features

Fixes vs v1:
  * target is r(t+1), not r(t)                                (see features.py)
  * AR lag was chosen by test-set RMSE = look-ahead selection; now BIC on train only
  * AR live prediction used lags of r(t) to "predict" r(t) again; now uses r(t), r(t-1)...
  * models refit on an expanding window; scaling/selection fit on training rows only
  * Gradient boosting uses Huber loss (daily returns are fat-tailed)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CONFORMAL_WINDOW, INTERVAL_COVERAGE, MIN_TRAIN_DAYS, REFIT_EVERY
from features import AR_FEATURES, ML_FEATURES


# ══════════════════════════════════════════════════════════════════════
#  Models — each exposes fit(X_df, y) / predict(X_df) and its own columns
# ══════════════════════════════════════════════════════════════════════

class NaiveZero:
    columns = ["ret_0"]
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X))


class HistMean:
    columns = ["ret_0"]
    def fit(self, X, y):
        self.mu_ = float(np.mean(y)); return self
    def predict(self, X): return np.full(len(X), self.mu_)


class ARBIC:
    """AR(p) by OLS, p chosen from `candidates` by BIC on the training data only."""
    columns = AR_FEATURES

    def __init__(self, candidates=(1, 2, 3, 5, 10)):
        self.candidates = candidates

    def fit(self, X, y):
        Xa, y = X[self.columns].to_numpy(), np.asarray(y)
        n, best = len(y), None
        for p in self.candidates:
            A = np.column_stack([np.ones(n), Xa[:, :p]])
            beta, *_ = np.linalg.lstsq(A, y, rcond=None)
            sse = float(np.sum((y - A @ beta) ** 2))
            bic = n * np.log(sse / n) + (p + 1) * np.log(n)
            if best is None or bic < best[0]:
                best = (bic, p, beta)
        _, self.p_, self.beta_ = best
        return self

    def predict(self, X):
        Xa = X[self.columns].to_numpy()[:, : self.p_]
        return self.beta_[0] + Xa @ self.beta_[1:]


class SkWrapper:
    """Wrap an sklearn estimator so it only sees its own feature columns."""
    def __init__(self, est, columns=ML_FEATURES):
        self.est, self.columns = est, columns
    def fit(self, X, y):
        self.est.fit(X[self.columns].to_numpy(), np.asarray(y)); return self
    def predict(self, X):
        return self.est.predict(X[self.columns].to_numpy())


def model_factories(fast: bool = False) -> dict:
    n_trees = 150 if fast else 300
    return {
        "Naive": NaiveZero,
        "HistMean": HistMean,
        "AR": ARBIC,
        "Ridge": lambda: SkWrapper(make_pipeline(StandardScaler(),
                                                 RidgeCV(alphas=np.logspace(-2, 4, 25)))),
        "RandomForest": lambda: SkWrapper(RandomForestRegressor(
            n_estimators=n_trees, max_depth=5, min_samples_leaf=20, max_features=0.5,
            n_jobs=-1, random_state=42)),
        "GradientBoost": lambda: SkWrapper(GradientBoostingRegressor(
            loss="huber", n_estimators=n_trees, learning_rate=0.02, max_depth=3,
            subsample=0.7, min_samples_leaf=30, random_state=42)),
    }


# ══════════════════════════════════════════════════════════════════════
#  Expanding-window walk-forward back-test
# ══════════════════════════════════════════════════════════════════════

def expanding_window_backtest(feat: pd.DataFrame, factories: dict,
                              min_train: int = MIN_TRAIN_DAYS,
                              refit_every: int = REFIT_EVERY,
                              start_pos: int | None = None,
                              placebo: bool = False, seed: int = 0) -> pd.DataFrame:
    """
    For each block of `refit_every` forecast origins T, every model is trained on
    ALL rows strictly before T (their targets r(t+1) <= r(T) are already realised
    at the close of T) and then forecasts r(T+1). The training window expands.

    placebo=True shuffles the training targets: a sanity check — accuracy should
    then fall to the base rate. If it doesn't, the pipeline is leaking.
    """
    lab = feat[feat["target"].notna()]
    n = len(lab)
    start = max(min_train, start_pos or 0)
    if start >= n:
        raise ValueError(f"Not enough history: {n} labelled rows, need > {start}")
    rng = np.random.default_rng(seed)
    out = []
    for b in range(start, n, refit_every):
        train, test = lab.iloc[:b], lab.iloc[b: b + refit_every]
        assert train.index.max() < test.index.min()          # no look-ahead, by construction
        y = train["target"].to_numpy()
        if placebo:
            y = rng.permutation(y)
        block = pd.DataFrame({
            "origin_date": test.index,
            "target_date": test["target_date"].to_numpy(),
            "close": test["close"].to_numpy(),
            "actual_ret": test["target"].to_numpy(),
            "train_size": len(train),
        })
        for name, make in factories.items():
            m = make().fit(train, y)
            block[f"pred_{name}"] = m.predict(test)
            if name == "AR":
                block["ar_lag"] = m.p_
        out.append(block)
    return pd.concat(out, ignore_index=True)


def conformal_halfwidth(residuals: np.ndarray, coverage: float = INTERVAL_COVERAGE) -> float:
    """Split-conformal half-width from absolute out-of-sample residuals."""
    r = np.sort(np.abs(residuals[~np.isnan(residuals)]))
    if len(r) == 0:
        return np.nan
    k = int(np.ceil((len(r) + 1) * coverage)) - 1
    return float(r[min(k, len(r) - 1)])


def forecast_latest(feat: pd.DataFrame, factories: dict, backtest: pd.DataFrame | None = None) -> dict:
    """Fit every model on all labelled rows and forecast the newest origin (last row)."""
    lab = feat[feat["target"].notna()]
    last = feat.iloc[[-1]]
    if pd.notna(last["target"].iloc[0]):
        raise ValueError("Last row already has a realised target — prices may be stale.")
    res = {}
    for name, make in factories.items():
        m = make().fit(lab, lab["target"].to_numpy())
        pred = float(m.predict(last)[0])
        hw = np.nan
        if backtest is not None and f"pred_{name}" in backtest:
            tail = backtest.tail(CONFORMAL_WINDOW)
            hw = conformal_halfwidth((tail["actual_ret"] - tail[f"pred_{name}"]).to_numpy())
        res[name] = {"pred_ret": pred, "halfwidth": hw,
                     "ar_lag": getattr(m, "p_", None)}
    return res


def permutation_importance_oos(feat: pd.DataFrame, make, n_test: int = 250,
                               n_repeats: int = 10, seed: int = 0) -> pd.Series:
    """
    Out-of-sample permutation importance: train on everything before the last
    `n_test` labelled days, then measure how much MSE rises on those days when
    each feature is shuffled. Positive = the feature carried real OOS signal.
    """
    lab = feat[feat["target"].notna()]
    train, test = lab.iloc[:-n_test], lab.iloc[-n_test:]
    m = make().fit(train, train["target"].to_numpy())
    y = test["target"].to_numpy()
    base = np.mean((y - m.predict(test)) ** 2)
    rng = np.random.default_rng(seed)
    cols = getattr(m, "columns", ML_FEATURES)
    imp = {}
    for col in cols:
        deltas = []
        for _ in range(n_repeats):
            t2 = test.copy()
            t2[col] = rng.permutation(t2[col].to_numpy())
            deltas.append(np.mean((y - m.predict(t2)) ** 2) - base)
        imp[col] = np.mean(deltas) / base * 100       # % increase in MSE
    return pd.Series(imp).sort_values(ascending=False)
