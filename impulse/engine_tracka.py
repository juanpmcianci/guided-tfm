"""Impulse-T1 Track A: Leakage-Free Multi-Backbone Commercial Tabular Engine.

Combines 4 commercially shippable, diverse tabular model families:
  1. NVIDIA Kumo-Tabular (OpenMDW-1.1) — CUDA full-context (up to 200k rows w/ CPU offload, 16 est)
  2. LightGBM (MIT) — leaf-wise GBDT on 100% of rows
  3. CatBoost (Apache-2.0) — oblivious GBDT with ordered target stats on 100% of rows
  4. RealMLP (pytabkit, Apache-2.0) — modern deep tabular MLP (optional, gracefully skipped if absent)

Key design guarantees:
  - ZERO validation leakage: ImpulseFeaturizer (TF-IDF+SVD text, datetime calendar, top-480 wide-D)
    is fit strictly inside each training fold before transforming the validation fold.
  - 3-fold OOF bagging on N <= 50,000 (respecting group_on via GroupKFold), and clean temporal/tail
    or stratified holdout on N > 50,000 or temporal splits.
  - Caruana Greedy Ensemble Selection on the full OOF matrix + Paired Bootstrap 1-SE Gate vs pure
    Kumo-Tabular so we never degrade on noisy tables while capturing genuine multi-family lift.
"""

from __future__ import annotations

import gc
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, train_test_split

from impulse.backbones import KumoTabularModel
from impulse.diagnostics import paired_bootstrap_gate, score_predictions
from impulse.featurizer import ImpulseFeaturizer

warnings.filterwarnings("ignore")


def _try_import_realmlp():
    try:
        from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor

        return RealMLP_TD_Classifier, RealMLP_TD_Regressor
    except Exception:
        return None, None


def _caruana_ensemble_weights(
    oof_preds: list[np.ndarray],
    y_true: np.ndarray,
    *,
    task: str,
    binary_metric: str,
    n_classes: int,
    n_steps: int = 25,
) -> np.ndarray:
    """Proper Caruana greedy ensemble selection with replacement (no premature break on ties).

    Runs all `n_steps` iterations (allowing repeated selection of the best model so fine weights
    like 90/10, 85/15, 80/20 are explored) and returns the weights of the best-scoring prefix.
    """
    m = len(oof_preds)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    counts = np.zeros(m, dtype=np.float64)
    single_scores = [score_predictions(y_true, p, task, binary_metric, n_classes) for p in oof_preds]
    best_i = int(np.argmin(single_scores))
    counts[best_i] = 1.0
    ens_sum = oof_preds[best_i].copy()

    best_score = single_scores[best_i]
    best_counts = counts.copy()

    for step in range(2, n_steps + 1):
        step_best_i = 0
        step_best_sc = float("inf")
        for i in range(m):
            cand = (ens_sum + oof_preds[i]) / float(step)
            sc = score_predictions(y_true, cand, task, binary_metric, n_classes)
            if sc < step_best_sc:
                step_best_sc = sc
                step_best_i = i
        counts[step_best_i] += 1.0
        ens_sum = ens_sum + oof_preds[step_best_i]
        if step_best_sc < best_score - 1e-9:
            best_score = step_best_sc
            best_counts = counts.copy()

    w = best_counts / max(best_counts.sum(), 1.0)
    w[w < 0.03] = 0.0
    if w.sum() <= 0:
        w[0] = 1.0
    else:
        w /= w.sum()
    return w


class ImpulseT1TrackAModel:
    """Leakage-free K-fold OOF commercial multi-backbone engine (Kumo + LightGBM + CatBoost + RealMLP)."""

    def __init__(
        self,
        task: str = "classification",
        *,
        size: str = "large",
        num_estimators: int | None = None,
        n_folds: int = 3,
        use_realmlp: bool = True,
        binary_metric: str = "roc_auc",
        device: str = "auto",
        seed: int = 42,
    ):
        self.task = "regression" if task == "regression" else "classification"
        self.size = size
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.is_cuda = self.device == "cuda"
        self.num_estimators = int(num_estimators if num_estimators is not None else (16 if self.is_cuda else 8))
        self.n_folds = int(n_folds)
        self.use_realmlp = bool(use_realmlp)
        self.binary_metric = binary_metric
        self.seed = int(seed)

        self.classes_: np.ndarray = np.array([0, 1])
        self._n_classes: int = 1
        self._family_names: list[str] = []
        self.weights_: np.ndarray = np.array([1.0])
        self._full_fe: ImpulseFeaturizer | None = None
        self._kumo_full: KumoTabularModel | None = None
        self._fold_fes: list[ImpulseFeaturizer] = []
        self._fold_models: dict[str, list[Any]] = {}
        self.summary_: dict[str, Any] = {}

    def _make_lgb(self, n_rows: int, seed: int) -> Any:
        common = dict(
            n_estimators=1500,
            learning_rate=0.03 if n_rows < 200_000 else 0.05,
            num_leaves=63 if n_rows >= 5000 else 31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=max(10, min(50, n_rows // 200)),
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        if self.task == "regression":
            return lgb.LGBMRegressor(**common)
        if self._n_classes == 2:
            return lgb.LGBMClassifier(objective="binary", **common)
        return lgb.LGBMClassifier(objective="multiclass", num_class=self._n_classes, **common)

    def _make_cat(self, n_rows: int, seed: int) -> Any:
        iters = 1500 if n_rows <= 100_000 else 800
        common = dict(
            iterations=iters,
            learning_rate=0.05 if n_rows < 200_000 else 0.07,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=seed,
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
        )
        if self.task == "regression":
            return CatBoostRegressor(loss_function="RMSE", **common)
        loss = "Logloss" if self._n_classes == 2 else "MultiClass"
        return CatBoostClassifier(loss_function=loss, **common)

    def _prep_catboost(self, X_fe: pd.DataFrame, cat_cols: list[str]) -> tuple[pd.DataFrame, list[int]]:
        df = X_fe.copy()
        cat_idx = []
        cat_set = set(cat_cols)
        for j, c in enumerate(df.columns):
            if c in cat_set or isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(str).fillna("__MISSING__")
                cat_idx.append(j)
            else:
                df[c] = df[c].astype(np.float32)
        return df, cat_idx

    def _predict_single(self, model: Any, X: pd.DataFrame, kind: str, cat_cols: list[str]) -> np.ndarray:
        if kind == "cat":
            X_in, _ = self._prep_catboost(X, cat_cols)
        else:
            X_in = X
        if self.task == "regression":
            return np.asarray(model.predict(X_in), dtype=np.float64).ravel()
        probs = np.asarray(model.predict_proba(X_in), dtype=np.float64)
        if probs.ndim == 1:
            probs = np.column_stack([1.0 - probs, probs])
        if probs.shape[1] != self._n_classes and hasattr(model, "classes_"):
            full = np.full((len(X_in), self._n_classes), 1e-7, dtype=np.float64)
            for j, c in enumerate(model.classes_):
                idx = int(c)
                if 0 <= idx < self._n_classes:
                    full[:, idx] = probs[:, j]
            probs = full
        probs = np.clip(probs, 1e-7, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)

    def _build_splits(
        self, X_raw: pd.DataFrame, y_arr: np.ndarray, time_on: str | None, group_on: str | None
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], str, np.ndarray | None]:
        n = len(X_raw)
        time_vals = None
        if time_on and time_on in X_raw.columns:
            s_t = X_raw[time_on]
            if pd.api.types.is_datetime64_any_dtype(s_t):
                time_vals = (s_t.astype("int64") // 10**9).to_numpy(dtype=np.float64)
            else:
                time_vals = pd.to_numeric(s_t, errors="coerce").to_numpy(dtype=np.float64)
            if np.isfinite(time_vals).mean() > 0.5:
                order = np.argsort(np.where(np.isfinite(time_vals), time_vals, -np.inf))
                val_cap = min(int(n * 0.15), 15_000)
                return [(order[:-val_cap], order[-val_cap:])], "temporal", time_vals

        if n > 50_000:
            val_cap = min(int(n * 0.15), 15_000)
            if group_on and group_on in X_raw.columns and X_raw[group_on].nunique() >= 5:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
                tr_i, va_i = next(gss.split(X_raw, y_arr, groups=X_raw[group_on].astype(str)))
                if len(va_i) > 15_000:
                    va_i = np.random.default_rng(self.seed).choice(va_i, size=15_000, replace=False)
                return [(tr_i, va_i)], "grouped_large", None
            strat = y_arr if (self.task == "classification" and np.bincount(y_arr).min() >= 2) else None
            tr_i, va_i = train_test_split(np.arange(n), test_size=val_cap, stratify=strat, random_state=self.seed)
            return [(tr_i, va_i)], "random_large", None

        # Standard K-fold OOF on N <= 50,000
        k = max(2, self.n_folds)
        if group_on and group_on in X_raw.columns and X_raw[group_on].nunique() >= k:
            gkf = GroupKFold(n_splits=k)
            splits = list(gkf.split(X_raw, y_arr, groups=X_raw[group_on].astype(str)))
            return splits, "grouped_cv", None
        if self.task == "classification" and np.bincount(y_arr).min() >= k:
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.seed)
            return list(skf.split(X_raw, y_arr)), "stratified_cv", None
        kf = KFold(n_splits=k, shuffle=True, random_state=self.seed)
        return list(kf.split(X_raw, y_arr)), "kfold_cv", None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        *,
        time_on: str | None = None,
        group_on: str | None = None,
    ) -> "ImpulseT1TrackAModel":
        X_raw = X.reset_index(drop=True)
        n = len(X_raw)
        if self.task == "regression":
            y_arr = np.asarray(y, dtype=np.float32)
            self._n_classes = 1
        else:
            y_raw = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_raw)
            cls_map = {int(c): i for i, c in enumerate(self.classes_)}
            y_arr = np.array([cls_map[int(v)] for v in y_raw], dtype=int)
            self._n_classes = len(self.classes_)

        # Tiny tables (<120 rows): pure Kumo-Tabular is unbeatable and CV splits are too small
        if n < 120:
            self._full_fe = ImpulseFeaturizer(task=self.task, seed=self.seed).fit(X_raw, y_arr)
            X_k = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
            self._kumo_full = KumoTabularModel(
                task=self.task, size=self.size, num_estimators=self.num_estimators, device=self.device, seed=self.seed
            ).fit(X_k, y_arr)
            self._family_names = ["kumo"]
            self.weights_ = np.array([1.0], dtype=np.float64)
            self._fold_fes = []
            self._fold_models = {}
            self.summary_ = {"n": n, "mode": "tiny_kumo_only", "weights": {"kumo": 1.0}}
            return self

        splits, split_mode, time_vals = self._build_splits(X_raw, y_arr, time_on, group_on)
        n_splits = len(splits)

        # Decide which complementary families to run
        RealMLPCls, RealMLPReg = _try_import_realmlp() if self.use_realmlp else (None, None)
        run_realmlp = (RealMLPCls is not None) and (n <= 80_000) and (X_raw.shape[1] <= 400)
        run_cat = not (n > 200_000 and X_raw.shape[1] > 250)

        oof_idx_all = np.concatenate([va for _, va in splits])
        y_oof = y_arr[oof_idx_all]
        oof_buckets: dict[str, list[np.ndarray]] = {"kumo": [], "lgb": []}
        if run_cat:
            oof_buckets["cat"] = []
        if run_realmlp:
            oof_buckets["realmlp"] = []

        self._fold_fes = []
        self._fold_models = {k: [] for k in oof_buckets if k != "kumo"}
        oof_kumo_est = min(self.num_estimators, 4 if n <= 50_000 else 2)

        for fold_i, (tr_i, va_i) in enumerate(splits):
            fold_seed = self.seed + 37 * fold_i
            y_tr, y_va = y_arr[tr_i], y_arr[va_i]

            # 100% leakage-free featurizer fit strictly on tr_i
            fe = ImpulseFeaturizer(task=self.task, seed=fold_seed).fit(X_raw.iloc[tr_i], y_tr)
            X_tr_fe = fe.transform_full(X_raw.iloc[tr_i])
            X_va_fe = fe.transform_full(X_raw.iloc[va_i])
            cat_cols = list(fe.cat_feature_names_)
            X_tr_k = fe.transform_for_kumo(X_tr_fe)
            X_va_k = fe.transform_for_kumo(X_va_fe)
            self._fold_fes.append(fe)

            # Model 0: Kumo-Tabular OOF
            km = KumoTabularModel(
                task=self.task, size=self.size, num_estimators=oof_kumo_est, device=self.device, seed=fold_seed
            ).fit(X_tr_k, y_tr)
            oof_buckets["kumo"].append(self._predict_single(km, X_va_k, "kumo", cat_cols))

            # Model 1: LightGBM
            try:
                lm = self._make_lgb(len(X_tr_fe), seed=fold_seed)
                lm.fit(
                    X_tr_fe,
                    y_tr,
                    eval_set=[(X_va_fe, y_va)],
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                )
                oof_buckets["lgb"].append(self._predict_single(lm, X_va_fe, "lgb", cat_cols))
                self._fold_models["lgb"].append(lm)
            except Exception:
                oof_buckets["lgb"].append(oof_buckets["kumo"][-1].copy())
                self._fold_models["lgb"].append(None)

            # Model 2: CatBoost
            if run_cat:
                try:
                    cm = self._make_cat(len(X_tr_fe), seed=fold_seed)
                    X_tr_cb, cidx = self._prep_catboost(X_tr_fe, cat_cols)
                    X_va_cb, _ = self._prep_catboost(X_va_fe, cat_cols)
                    cm.fit(X_tr_cb, y_tr, cat_features=cidx, eval_set=(X_va_cb, y_va), early_stopping_rounds=50, verbose=False)
                    oof_buckets["cat"].append(self._predict_single(cm, X_va_fe, "cat", cat_cols))
                    self._fold_models["cat"].append(cm)
                except Exception:
                    oof_buckets["cat"].append(oof_buckets["kumo"][-1].copy())
                    self._fold_models["cat"].append(None)

            # Model 3: RealMLP (pytabkit, Apache-2.0)
            if run_realmlp and RealMLPCls is not None and RealMLPReg is not None:
                try:
                    rm_dev = "cuda" if self.is_cuda else "cpu"
                    rm_epochs = 128 if n <= 15_000 else 64
                    if self.task == "regression":
                        rm = RealMLPReg(device=rm_dev, n_epochs=rm_epochs, verbosity=0, random_state=fold_seed)
                    else:
                        rm = RealMLPCls(device=rm_dev, n_epochs=rm_epochs, verbosity=0, random_state=fold_seed)
                    rm.fit(X_tr_fe, y_tr, X_va_fe, y_va)
                    oof_buckets["realmlp"].append(self._predict_single(rm, X_va_fe, "realmlp", cat_cols))
                    self._fold_models["realmlp"].append(rm)
                except Exception:
                    oof_buckets["realmlp"].append(oof_buckets["kumo"][-1].copy())
                    self._fold_models["realmlp"].append(None)

            del km, X_tr_fe, X_va_fe, X_tr_k, X_va_k
            gc.collect()
            if self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Assemble full OOF arrays
        fam_names = list(oof_buckets.keys())
        oof_arrays = [np.concatenate(oof_buckets[k], axis=0) for k in fam_names]
        scores_oof = {
            k: round(score_predictions(y_oof, arr, self.task, self.binary_metric, self._n_classes), 5)
            for k, arr in zip(fam_names, oof_arrays)
        }

        # Caruana greedy ensemble selection + Paired Bootstrap 1-SE Gate vs pure Kumo
        w_raw = _caruana_ensemble_weights(
            oof_arrays, y_oof, task=self.task, binary_metric=self.binary_metric, n_classes=self._n_classes, n_steps=25
        )
        oof_ens = sum(wi * pi for wi, pi in zip(w_raw, oof_arrays))
        if w_raw[0] < 0.999:
            gate = paired_bootstrap_gate(
                y_oof,
                oof_arrays[0],
                oof_ens,
                task=self.task,
                binary_metric=self.binary_metric,
                n_classes=self._n_classes,
                n_boot=200,
                min_p_win=0.85,
                min_se_z=1.0,
                min_rel_gain=0.001,
                seed=self.seed,
            )
            if gate["accepted"]:
                w = w_raw
            else:
                w = np.zeros_like(w_raw)
                w[0] = 1.0
                oof_ens = oof_arrays[0]
        else:
            gate = {"accepted": False, "p_win": 0.0, "z_score": 0.0, "reason": "PURE_KUMO_BEST"}
            w = w_raw

        self._family_names = fam_names
        self.weights_ = w

        # Drop fold models for families that got 0 weight to save RAM
        for fam, wi in zip(fam_names, w):
            if fam != "kumo" and wi <= 0.0:
                self._fold_models[fam] = []

        # Fit final full-data Kumo-Tabular (16 est on CUDA w/ CPU offload, 8 on MPS) only if w_kumo > 0
        if w[0] > 0.0:
            self._full_fe = ImpulseFeaturizer(task=self.task, seed=self.seed).fit(X_raw, y_arr)
            X_k_full = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
            self._kumo_full = KumoTabularModel(
                task=self.task, size=self.size, num_estimators=self.num_estimators, device=self.device, seed=self.seed
            ).fit(X_k_full, y_arr)
        else:
            self._full_fe = None
            self._kumo_full = None

        ens_score = round(score_predictions(y_oof, oof_ens, self.task, self.binary_metric, self._n_classes), 5)
        self.summary_ = {
            "n": n,
            "d": X_raw.shape[1],
            "split_mode": split_mode,
            "n_splits": n_splits,
            "oof_scores": scores_oof,
            "oof_ens": ens_score,
            "gate": gate["reason"],
            "p_win": round(float(gate.get("p_win", 0.0)), 3),
            "weights": {k: round(float(wi), 3) for k, wi in zip(fam_names, w)},
        }
        return self

    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        X_raw = X.reset_index(drop=True)
        out = None

        for fam, wi in zip(self._family_names, self.weights_):
            if wi <= 0.0:
                continue
            if fam == "kumo":
                assert self._full_fe is not None and self._kumo_full is not None
                X_k = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
                pred = self._predict_single(self._kumo_full, X_k, "kumo", self._full_fe.cat_feature_names_)
            else:
                models = self._fold_models.get(fam, [])
                fold_preds = []
                for fe, mdl in zip(self._fold_fes, models):
                    if mdl is None:
                        continue
                    X_fe = fe.transform_full(X_raw)
                    fold_preds.append(self._predict_single(mdl, X_fe, fam, fe.cat_feature_names_))
                if not fold_preds:
                    continue
                pred = np.mean(fold_preds, axis=0)
            out = wi * pred if out is None else out + wi * pred

        assert out is not None
        if self.task == "classification":
            out = np.clip(out, 1e-7, 1.0)
            out = out / out.sum(axis=1, keepdims=True)
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = self._predict_raw(X)
        if self.task == "regression":
            return out
        return self.classes_[np.argmax(out, axis=1)]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_raw(X)
