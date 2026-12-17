"""Data-only input defaults for TabICLv2 (THEORY_NOTE §10, F1/Arm A results).

Two train-only decisions, no LLM:

1. Near-unique string columns (n_unique > 50% of train rows). TabICL encodes strings as categories, so an ID or
   a file path becomes a huge, useless category and a numeric/datetime stored as text loses its order.
     >= 95% parse as numbers   -> float
     >= 95% parse as datetimes -> seconds since epoch
     otherwise                 -> drop
2. Input normalisation. `norm_methods` is not a symmetry of the prior (Prop. 3), so the ensemble default
   ["none", "power"] can be beaten by a single method. Pick among {both, none, power} by inner K-fold CV on the
   training rows. With `rule="1se"` the default is kept unless the paired fold-wise improvement exceeds one
   standard error (guards against selection noise on small tables).

Usage:
    m = TabICLDefaults(task="binary").fit(X_tr, y_tr)
    p = m.predict_proba(X_te)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

NORMS: dict[str, list[str]] = {"both": ["none", "power"], "none": ["none"], "power": ["power"]}


# ------------------------------------------------------------------------------------------------ string rule
def fit_string_rule(X: pd.DataFrame, unique_frac: float = 0.5, parse_frac: float = 0.95) -> dict[str, str]:
    rule = {}
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            rule[c] = "datetime"
            continue
        s = s.astype("string")
        if s.nunique() <= unique_frac * len(s):
            continue
        if pd.to_numeric(s, errors="coerce").notna().mean() >= parse_frac:
            rule[c] = "numeric"
        elif pd.to_datetime(s, errors="coerce", format="mixed", utc=True).notna().mean() >= parse_frac:
            rule[c] = "datetime"
        else:
            rule[c] = "drop"
    return rule


def apply_string_rule(X: pd.DataFrame, rule: dict[str, str]) -> pd.DataFrame:
    X = X.copy()
    for c, a in rule.items():
        if c not in X.columns:
            continue
        if a == "drop":
            X = X.drop(columns=c)
        elif a == "numeric":
            X[c] = pd.to_numeric(X[c].astype("string"), errors="coerce").astype(float)
        else:
            t = pd.to_datetime(X[c].astype("string"), errors="coerce", format="mixed", utc=True)
            X[c] = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype(float)
    return X


# ------------------------------------------------------------------------------------------------ estimator
def pick_norm(fold_losses: dict[str, np.ndarray], mode: str = "1se") -> str:
    """argmin of mean CV loss; with mode="1se", leave the default unless the paired gain exceeds one SE."""
    means = {nm: float(np.mean(v)) for nm, v in fold_losses.items()}
    best = min(means, key=means.get)
    if mode == "argmin" or best == "both":
        return best
    diff = np.asarray(fold_losses["both"]) - np.asarray(fold_losses[best])  # > 0: best is better
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.inf
    return best if diff.mean() > se else "both"


def _loss(task: str, y: np.ndarray, p: np.ndarray, k: int) -> float:
    if task == "regression":
        return float(np.sqrt(np.mean((y - p) ** 2)) / (np.std(y) or 1.0))
    if task == "binary":
        return float(1 - roc_auc_score(y, p[:, 1])) if len(np.unique(y)) == 2 else float(log_loss(y, p, labels=[0, 1]))
    return float(log_loss(y, np.clip(p, 1e-7, 1), labels=list(range(k))))


@dataclass
class TabICLDefaults:
    task: str  # "binary" | "multiclass" | "regression"
    n_estimators: int = 8
    cv_estimators: int = 4
    folds: int = 3
    norm_select: str = "1se"  # "1se" | "argmin" | "off"
    string_rule: bool = True
    device: str = "mps"
    random_state: int = 0
    rule_: dict = field(default_factory=dict, init=False)
    norm_: str = field(default="both", init=False)
    cv_: dict = field(default_factory=dict, init=False)

    # -- TabICL wrapper
    def _make(self, n_est: int, norm: str):
        from tabicl import TabICLClassifier, TabICLRegressor
        kw = dict(n_estimators=n_est, norm_methods=NORMS[norm], device=self.device, random_state=self.random_state,
                  allow_auto_download=False, verbose=False, batch_size=2)
        return TabICLRegressor(**kw) if self.task == "regression" else TabICLClassifier(**kw)

    def _fit_predict(self, A, ya, B, n_est, norm) -> np.ndarray:
        m = self._make(n_est, norm).fit(A.reset_index(drop=True), ya)
        if self.task == "regression":
            return m.predict(B.reset_index(drop=True))
        p = np.zeros((len(B), self.k_))
        p[:, m.classes_.astype(int)] = m.predict_proba(B.reset_index(drop=True))
        p = np.clip(p, 1e-7, 1)
        return p / p.sum(1, keepdims=True)

    # -- public API
    def fit(self, X: pd.DataFrame, y) -> "TabICLDefaults":
        X = X.reset_index(drop=True)
        y = np.asarray(y, float if self.task == "regression" else int)
        self.k_ = 1 if self.task == "regression" else int(y.max()) + 1
        self.rule_ = fit_string_rule(X) if self.string_rule else {}
        Xr = apply_string_rule(X, self.rule_)
        if Xr.shape[1] == 0:  # never drop everything
            self.rule_, Xr = {}, X
        self.norm_ = "both"
        if self.norm_select != "off" and len(y) >= 3 * self.folds:
            cv = (KFold(self.folds, shuffle=True, random_state=self.random_state) if self.task == "regression"
                  else StratifiedKFold(self.folds, shuffle=True, random_state=self.random_state))
            losses = {nm: [] for nm in NORMS}
            for a, b in cv.split(Xr, None if self.task == "regression" else y):
                for nm in NORMS:
                    p = self._fit_predict(Xr.iloc[a], y[a], Xr.iloc[b], self.cv_estimators, nm)
                    losses[nm].append(_loss(self.task, y[b], p, self.k_))
            self.cv_folds_ = {nm: np.asarray(v) for nm, v in losses.items()}
            self.cv_ = {nm: float(v.mean()) for nm, v in self.cv_folds_.items()}
            self.norm_ = pick_norm(self.cv_folds_, self.norm_select)
        self.model_ = self._make(self.n_estimators, self.norm_).fit(Xr, y)
        return self

    def _X(self, X: pd.DataFrame) -> pd.DataFrame:
        return apply_string_rule(X.reset_index(drop=True), self.rule_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.task == "regression":
            return self.model_.predict(self._X(X))
        return self.predict_proba(X).argmax(1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.zeros((len(X), self.k_))
        p[:, self.model_.classes_.astype(int)] = self.model_.predict_proba(self._X(X))
        p = np.clip(p, 1e-7, 1)
        return p / p.sum(1, keepdims=True)
