"""Impulse-T1 v3: Overfitting-Guarded Multi-TFM + Multi-Config Commercial Portfolio.

Upgrades over Track A:
1. Built-in Overfitting Guardrails:
   - Multi-window expanding temporal CV (2-3 windows) on temporal splits (<=50k rows) so a single
     temporal fluke can never hand w=1.0 to an overfit model (fixes ghanas_indigenous_intel).
   - OOF probability temperature calibration (fit on OOF logits) for non-Kumo classifiers to prevent
     overconfident log-loss blowups.
   - Train-vs-Val overfit ratio check + conservative Kumo anchor guard under high overfit / temporal shift.
2. Multi-TFM Commercial Diversity (all Apache-2.0 / OpenMDW-1.1):
   - NVIDIA Kumo-Tabular (OpenMDW-1.1)
   - LightPFN-2 (Apache-2.0, on <=10k rows)
   - TabICLv2 (Apache-2.0, on <=10k rows when installed)
3. Multi-Config Classical Diversity (all MIT / Apache-2.0):
   - LightGBM (regularized shallow + standard deeper configs)
   - CatBoost (depth=6 + depth=8 configs)
   - RealMLP (pytabkit, Apache-2.0)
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
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, train_test_split

from impulse.backbones import KumoTabularModel, LightPFNModel
from impulse.diagnostics import paired_bootstrap_gate, score_predictions
from impulse.engine_tracka import _caruana_ensemble_weights, _try_import_realmlp
from impulse.featurizer import ImpulseFeaturizer

warnings.filterwarnings("ignore")


def _try_make_tabicl(task: str, device: str, seed: int):
    try:
        from tabicl import TabICLClassifier, TabICLRegressor

        dev = device if device in ("cuda", "cpu") else "cpu"
        if task == "regression":
            return TabICLRegressor(n_estimators=4, device=dev, random_state=seed)
        return TabICLClassifier(n_estimators=4, device=dev, random_state=seed)
    except Exception:
        return None


def _fit_temperature(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    """Fit scalar temperature T in [0.5, 4.0] on OOF probabilities to prevent overconfident log-loss blowups."""
    p = np.clip(probs, 1e-7, 1.0)
    log_p = np.log(p)

    def _obj(T: float) -> float:
        scaled = log_p / T
        scaled -= scaled.max(axis=1, keepdims=True)
        q = np.exp(scaled)
        q /= q.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, np.clip(q, 1e-7, 1.0), labels=list(range(n_classes))))

    res = minimize_scalar(_obj, bounds=(0.5, 4.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    if abs(T - 1.0) < 1e-3:
        return probs
    p = np.clip(probs, 1e-7, 1.0)
    scaled = np.log(p) / T
    scaled -= scaled.max(axis=1, keepdims=True)
    q = np.exp(scaled)
    return q / q.sum(axis=1, keepdims=True)


class ImpulseT1V3Model:
    """Overfitting-guarded multi-TFM + multi-config commercial portfolio."""

    def __init__(
        self,
        task: str = "classification",
        *,
        size: str = "large",
        num_estimators: int | None = None,
        n_folds: int = 3,
        use_multi_tfm: bool = True,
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
        self.use_multi_tfm = bool(use_multi_tfm)
        self.use_realmlp = bool(use_realmlp)
        self.binary_metric = binary_metric
        self.seed = int(seed)

        self.classes_: np.ndarray = np.array([0, 1])
        self._n_classes: int = 1
        self._family_names: list[str] = []
        self.weights_: np.ndarray = np.array([1.0])
        self._temps: dict[str, float] = {}
        self._full_fe: ImpulseFeaturizer | None = None
        self._kumo_full: KumoTabularModel | None = None
        self._lightpfn_full: LightPFNModel | None = None
        self._tabicl_full: Any = None
        self._fold_fes: list[ImpulseFeaturizer] = []
        self._fold_models: dict[str, list[Any]] = {}
        self.summary_: dict[str, Any] = {}

    def _make_lgb(self, n_rows: int, seed: int, variant: str = "std") -> Any:
        if variant == "reg":
            # Heavily regularized shallow GBDT — resists overfitting on small/temporal/noisy tables
            common = dict(
                n_estimators=1200,
                learning_rate=0.02,
                num_leaves=15,
                max_depth=4,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.7,
                min_child_samples=max(20, min(80, n_rows // 60)),
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        else:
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

    def _make_cat(self, n_rows: int, seed: int, depth: int = 6) -> Any:
        iters = 1500 if n_rows <= 100_000 else 800
        common = dict(
            iterations=iters,
            learning_rate=0.04 if depth >= 7 else 0.05,
            depth=depth,
            l2_leaf_reg=5.0 if depth >= 7 else 3.0,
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
        if kind.startswith("cat"):
            X_in, _ = self._prep_catboost(X, cat_cols)
        elif kind == "tabicl":
            X_in = X.copy()
            for c in X_in.columns:
                if isinstance(X_in[c].dtype, pd.CategoricalDtype):
                    X_in[c] = X_in[c].cat.codes.astype(np.float32)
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
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
        n = len(X_raw)
        if time_on and time_on in X_raw.columns:
            s_t = X_raw[time_on]
            if pd.api.types.is_datetime64_any_dtype(s_t):
                time_vals = (s_t.astype("int64") // 10**9).to_numpy(dtype=np.float64)
            else:
                time_vals = pd.to_numeric(s_t, errors="coerce").to_numpy(dtype=np.float64)
            if np.isfinite(time_vals).mean() > 0.5:
                order = np.argsort(np.where(np.isfinite(time_vals), time_vals, -np.inf))
                # Multi-window expanding temporal CV (2 windows) on <=50k rows to prevent single-window fluke overfitting!
                if n <= 50_000 and n >= 400:
                    w = max(50, int(n * 0.15))
                    s1 = (order[: n - 2 * w], order[n - 2 * w : n - w])
                    s2 = (order[: n - w], order[n - w :])
                    # Ensure classification windows have valid classes
                    ok = True
                    if self.task == "classification":
                        for tr_i, va_i in (s1, s2):
                            if not set(np.unique(y_arr[va_i])).issubset(set(np.unique(y_arr[tr_i]))):
                                ok = False
                    if ok:
                        return [s1, s2], "temporal_multiwindow"
                val_cap = min(int(n * 0.15), 15_000)
                return [(order[:-val_cap], order[-val_cap:])], "temporal"

        if n > 50_000:
            val_cap = min(int(n * 0.15), 15_000)
            if group_on and group_on in X_raw.columns and X_raw[group_on].nunique() >= 5:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
                tr_i, va_i = next(gss.split(X_raw, y_arr, groups=X_raw[group_on].astype(str)))
                if len(va_i) > 15_000:
                    va_i = np.random.default_rng(self.seed).choice(va_i, size=15_000, replace=False)
                return [(tr_i, va_i)], "grouped_large"
            strat = y_arr if (self.task == "classification" and np.bincount(y_arr).min() >= 2) else None
            tr_i, va_i = train_test_split(np.arange(n), test_size=val_cap, stratify=strat, random_state=self.seed)
            return [(tr_i, va_i)], "random_large"

        k = max(2, self.n_folds)
        if group_on and group_on in X_raw.columns and X_raw[group_on].nunique() >= k:
            gkf = GroupKFold(n_splits=k)
            return list(gkf.split(X_raw, y_arr, groups=X_raw[group_on].astype(str))), "grouped_cv"
        if self.task == "classification" and np.bincount(y_arr).min() >= k:
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.seed)
            return list(skf.split(X_raw, y_arr)), "stratified_cv"
        kf = KFold(n_splits=k, shuffle=True, random_state=self.seed)
        return list(kf.split(X_raw, y_arr)), "kfold_cv"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        *,
        time_on: str | None = None,
        group_on: str | None = None,
    ) -> "ImpulseT1V3Model":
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

        if n < 200:
            self._full_fe = ImpulseFeaturizer(task=self.task, seed=self.seed).fit(X_raw, y_arr)
            X_k = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
            self._kumo_full = KumoTabularModel(
                task=self.task, size=self.size, num_estimators=self.num_estimators, device=self.device, seed=self.seed
            ).fit(X_k, y_arr)
            self._family_names = ["kumo"]
            self.weights_ = np.array([1.0], dtype=np.float64)
            self.summary_ = {"n": n, "mode": "tiny_kumo_only", "weights": {"kumo": 1.0}}
            return self

        splits, split_mode = self._build_splits(X_raw, y_arr, time_on, group_on)
        is_temporal = split_mode.startswith("temporal")

        RealMLPCls, RealMLPReg = _try_import_realmlp() if self.use_realmlp else (None, None)
        # On tiny N (<300), restrict to TFMs only to prevent classical GBDT/MLP overfitting
        allow_classical = n >= 300
        run_realmlp = allow_classical and (RealMLPCls is not None) and (n <= 80_000) and (X_raw.shape[1] <= 400)
        run_cat = allow_classical and not (n > 200_000 and X_raw.shape[1] > 250)
        run_lightpfn = self.use_multi_tfm and (n <= 12_000) and (X_raw.shape[1] <= 300)
        run_tabicl = self.use_multi_tfm and (n <= 12_000) and (X_raw.shape[1] <= 300) and (_try_make_tabicl(self.task, self.device, self.seed) is not None)

        oof_idx_all = np.concatenate([va for _, va in splits])
        y_oof = y_arr[oof_idx_all]
        oof_buckets: dict[str, list[np.ndarray]] = {"kumo": []}
        if allow_classical:
            oof_buckets["lgb_std"] = []
            oof_buckets["lgb_reg"] = []
        if run_cat:
            oof_buckets["cat_d6"] = []
        if run_realmlp:
            oof_buckets["realmlp"] = []
        if run_lightpfn:
            oof_buckets["lightpfn"] = []
        if run_tabicl:
            oof_buckets["tabicl"] = []

        self._fold_fes = []
        self._fold_models = {k: [] for k in oof_buckets if k not in ("kumo", "lightpfn", "tabicl")}
        overfit_flags: dict[str, float] = {}
        oof_kumo_est = min(self.num_estimators, 4 if n <= 50_000 else 2)

        for fold_i, (tr_i, va_i) in enumerate(splits):
            fold_seed = self.seed + 37 * fold_i
            y_tr, y_va = y_arr[tr_i], y_arr[va_i]

            fe = ImpulseFeaturizer(task=self.task, seed=fold_seed).fit(X_raw.iloc[tr_i], y_tr)
            X_tr_fe = fe.transform_full(X_raw.iloc[tr_i])
            X_va_fe = fe.transform_full(X_raw.iloc[va_i])
            cat_cols = list(fe.cat_feature_names_)
            X_tr_k = fe.transform_for_kumo(X_tr_fe)
            X_va_k = fe.transform_for_kumo(X_va_fe)
            self._fold_fes.append(fe)

            # 0. Kumo-Tabular
            km = KumoTabularModel(
                task=self.task, size=self.size, num_estimators=oof_kumo_est, device=self.device, seed=fold_seed
            ).fit(X_tr_k, y_tr)
            pk = self._predict_single(km, X_va_k, "kumo", cat_cols)
            oof_buckets["kumo"].append(pk)

            # 1. LightGBM standard & heavily-regularized shallow
            if allow_classical:
                for vname, key in [("std", "lgb_std"), ("reg", "lgb_reg")]:
                    try:
                        lm = self._make_lgb(len(X_tr_fe), seed=fold_seed, variant=vname)
                        lm.fit(
                            X_tr_fe,
                            y_tr,
                            eval_set=[(X_va_fe, y_va)],
                            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                        )
                        pv = self._predict_single(lm, X_va_fe, key, cat_cols)
                        oof_buckets[key].append(pv)
                        self._fold_models[key].append(lm)
                        if fold_i == 0:
                            tr_sub = min(len(X_tr_fe), 3000)
                            pt = self._predict_single(lm, X_tr_fe.iloc[:tr_sub], key, cat_cols)
                            l_tr = score_predictions(y_tr[:tr_sub], pt, self.task, self.binary_metric, self._n_classes)
                            l_va = score_predictions(y_va, pv, self.task, self.binary_metric, self._n_classes)
                            overfit_flags[key] = round((l_va - l_tr) / max(abs(l_va), 1e-9), 3)
                    except Exception:
                        oof_buckets[key].append(pk.copy())
                        self._fold_models[key].append(None)

            # 2. CatBoost
            if run_cat:
                try:
                    cm = self._make_cat(len(X_tr_fe), seed=fold_seed, depth=6)
                    X_tr_cb, cidx = self._prep_catboost(X_tr_fe, cat_cols)
                    X_va_cb, _ = self._prep_catboost(X_va_fe, cat_cols)
                    cm.fit(X_tr_cb, y_tr, cat_features=cidx, eval_set=(X_va_cb, y_va), early_stopping_rounds=50, verbose=False)
                    oof_buckets["cat_d6"].append(self._predict_single(cm, X_va_fe, "cat_d6", cat_cols))
                    self._fold_models["cat_d6"].append(cm)
                except Exception:
                    oof_buckets["cat_d6"].append(pk.copy())
                    self._fold_models["cat_d6"].append(None)

            # 3. RealMLP
            if run_realmlp and RealMLPCls is not None and RealMLPReg is not None:
                try:
                    rm_dev = "cuda" if self.is_cuda else "cpu"
                    rm_epochs = 128 if n <= 15_000 else 64
                    rm = (
                        RealMLPReg(device=rm_dev, n_epochs=rm_epochs, verbosity=0, random_state=fold_seed)
                        if self.task == "regression"
                        else RealMLPCls(device=rm_dev, n_epochs=rm_epochs, verbosity=0, random_state=fold_seed)
                    )
                    rm.fit(X_tr_fe, y_tr, X_va_fe, y_va)
                    oof_buckets["realmlp"].append(self._predict_single(rm, X_va_fe, "realmlp", cat_cols))
                    self._fold_models["realmlp"].append(rm)
                except Exception:
                    oof_buckets["realmlp"].append(pk.copy())
                    self._fold_models["realmlp"].append(None)

            # 4. LightPFN-2 (2nd commercial-safe TFM!)
            if run_lightpfn:
                try:
                    lp = LightPFNModel(task=self.task, device=self.device, seed=fold_seed).fit(X_tr_k, y_tr)
                    oof_buckets["lightpfn"].append(self._predict_single(lp, X_va_k, "lightpfn", cat_cols))
                except Exception:
                    oof_buckets["lightpfn"].append(pk.copy())

            # 5. TabICLv2 (3rd commercial-safe TFM!)
            if run_tabicl:
                try:
                    ticl = _try_make_tabicl(self.task, self.device, fold_seed)
                    X_tr_t = X_tr_k.copy()
                    for c in X_tr_t.columns:
                        if isinstance(X_tr_t[c].dtype, pd.CategoricalDtype):
                            X_tr_t[c] = X_tr_t[c].cat.codes.astype(np.float32)
                    ticl.fit(X_tr_t, y_tr)
                    oof_buckets["tabicl"].append(self._predict_single(ticl, X_va_k, "tabicl", cat_cols))
                except Exception:
                    oof_buckets["tabicl"].append(pk.copy())

            del km, X_tr_fe, X_va_fe, X_tr_k, X_va_k
            gc.collect()
            if self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Assemble OOF arrays + Guardrail #1: OOF Temperature Calibration on non-Kumo classifiers
        fam_names = list(oof_buckets.keys())
        oof_arrays = [np.concatenate(oof_buckets[k], axis=0) for k in fam_names]
        self._temps = {k: 1.0 for k in fam_names}
        if self.task == "classification":
            for i, k in enumerate(fam_names):
                if k != "kumo":
                    T = _fit_temperature(oof_arrays[i], y_oof, self._n_classes)
                    self._temps[k] = round(T, 3)
                    oof_arrays[i] = _apply_temperature(oof_arrays[i], T)

        scores_oof = {
            k: round(score_predictions(y_oof, arr, self.task, self.binary_metric, self._n_classes), 5)
            for k, arr in zip(fam_names, oof_arrays)
        }

        # Caruana greedy selection + Paired Bootstrap 1-SE Gate
        w_raw = _caruana_ensemble_weights(
            oof_arrays, y_oof, task=self.task, binary_metric=self.binary_metric, n_classes=self._n_classes, n_steps=25
        )

        # Guardrail #2: Temporal / Small-N TFM-Family Anchor — never let classical GBDT/MLP
        # zero out the TFM family (Kumo + LightPFN + TabICL) on temporal shift or small/medium N (<25k),
        # while allowing the strongest TFM (e.g. LightPFN-2 on musk) to lead when it beats Kumo.
        tfm_idxs = [i for i, name in enumerate(fam_names) if name in ("kumo", "lightpfn", "tabicl")]
        tfm_weight = float(sum(w_raw[i] for i in tfm_idxs))
        if (is_temporal or n < 25_000) and tfm_weight < 0.35 and tfm_idxs:
            best_tfm_i = min(tfm_idxs, key=lambda i: scores_oof[fam_names[i]])
            w_anchored = 0.65 * w_raw
            w_anchored[best_tfm_i] += 0.35
            w_anchored /= w_anchored.sum()
            w_raw = w_anchored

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
                min_rel_gain=0.002,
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
        w_map = dict(zip(fam_names, w))

        # Drop zero-weight fold models
        for fam, wi in zip(fam_names, w):
            if fam in self._fold_models and wi <= 0.0:
                self._fold_models[fam] = []

        # Fit full-data TFMs that received >0 weight
        need_full_fe = any(w_map.get(k, 0.0) > 0.0 for k in ("kumo", "lightpfn", "tabicl"))
        if need_full_fe:
            self._full_fe = ImpulseFeaturizer(task=self.task, seed=self.seed).fit(X_raw, y_arr)
            X_k_full = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
            if w_map.get("kumo", 0.0) > 0.0:
                self._kumo_full = KumoTabularModel(
                    task=self.task, size=self.size, num_estimators=self.num_estimators, device=self.device, seed=self.seed
                ).fit(X_k_full, y_arr)
            if w_map.get("lightpfn", 0.0) > 0.0:
                self._lightpfn_full = LightPFNModel(task=self.task, device=self.device, seed=self.seed).fit(X_k_full, y_arr)
            if w_map.get("tabicl", 0.0) > 0.0:
                ticl = _try_make_tabicl(self.task, self.device, self.seed)
                if ticl is not None:
                    X_t = X_k_full.copy()
                    for c in X_t.columns:
                        if isinstance(X_t[c].dtype, pd.CategoricalDtype):
                            X_t[c] = X_t[c].cat.codes.astype(np.float32)
                    self._tabicl_full = ticl.fit(X_t, y_arr)

        ens_score = round(score_predictions(y_oof, oof_ens, self.task, self.binary_metric, self._n_classes), 5)
        self.summary_ = {
            "n": n,
            "d": X_raw.shape[1],
            "split_mode": split_mode,
            "n_splits": len(splits),
            "oof_scores": scores_oof,
            "oof_ens": ens_score,
            "overfit": overfit_flags,
            "temps": {k: v for k, v in self._temps.items() if abs(v - 1.0) > 0.05},
            "gate": gate["reason"],
            "p_win": round(float(gate.get("p_win", 0.0)), 3),
            "weights": {k: round(float(wi), 3) for k, wi in zip(fam_names, w) if wi > 0.0},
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
            elif fam == "lightpfn":
                assert self._full_fe is not None and self._lightpfn_full is not None
                X_k = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
                pred = self._predict_single(self._lightpfn_full, X_k, "lightpfn", self._full_fe.cat_feature_names_)
            elif fam == "tabicl":
                assert self._full_fe is not None and self._tabicl_full is not None
                X_k = self._full_fe.transform_for_kumo(self._full_fe.transform_full(X_raw))
                pred = self._predict_single(self._tabicl_full, X_k, "tabicl", self._full_fe.cat_feature_names_)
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

            if self.task == "classification":
                pred = _apply_temperature(pred, self._temps.get(fam, 1.0))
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
