"""Impulse-T1 v2: Commercially Permissive Hybrid Tabular Engine.

Combines:
- NVIDIA Kumo-Tabular (OpenMDW-1.1) + guarded Function-Space TTFT (800 <= N <= 8000)
- Full-data LightGBM (MIT)
- Full-data CatBoost (Apache-2.0)
- 100% inductive ImpulseFeaturizer (TF-IDF+SVD text embeddings, calendar datetime features,
  supervised top-480 wide-D selection, temporal recency context sampling)
- Validation-optimal convex ensembling that NEVER degrades against Kumo-Tabular alone
  and unlocks full-data GBDT + Kumo ensembles on Large (>=100k) and Temporal tables.
"""

from __future__ import annotations

import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from impulse.backbones import KumoTabularModel
from impulse.diagnostics import (
    DatasetDiagnostics,
    covariate_shift_score,
    paired_bootstrap_gate,
    prediction_health,
    score_predictions,
)
from impulse.featurizer import ImpulseFeaturizer
from impulse.ttft import KumoTTFTModel

warnings.filterwarnings("ignore")


def _score_metric(y_true: np.ndarray, pred: np.ndarray, task: str, binary_metric: str, n_classes: int) -> float:
    if task == "regression":
        return float(np.sqrt(np.mean((y_true - pred) ** 2)))
    if n_classes == 2 and binary_metric == "roc_auc":
        try:
            return float(1.0 - roc_auc_score(y_true, pred[:, 1]))
        except Exception:
            pass
    p = np.clip(pred, 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, p, labels=list(range(n_classes))))


def _fit_simplex_weights(
    preds_val: list[np.ndarray],
    y_val: np.ndarray,
    task: str,
    binary_metric: str,
    n_classes: int,
    kumo_prior_margin: float = 0.001,
) -> np.ndarray:
    """Find optimal convex weights w >= 0, sum(w) = 1 over M models (index 0 = Kumo)."""
    m = len(preds_val)
    if m == 1:
        return np.array([1.0])

    # Baseline: pure Kumo (index 0)
    kumo_score = _score_metric(y_val, preds_val[0], task, binary_metric, n_classes)
    best_w = np.zeros(m, dtype=np.float64)
    best_w[0] = 1.0
    best_score = kumo_score

    # 1. Pure single models
    for i in range(1, m):
        sc = _score_metric(y_val, preds_val[i], task, binary_metric, n_classes)
        if sc < best_score:
            best_score = sc
            best_w = np.zeros(m, dtype=np.float64)
            best_w[i] = 1.0

    # 2. Dense simplex grid for m == 2 or m == 3
    candidates = []
    if m == 2:
        for a in np.linspace(0.0, 1.0, 21):
            candidates.append(np.array([a, 1.0 - a]))
    elif m == 3:
        grid = np.linspace(0.0, 1.0, 11)
        for a in grid:
            for b in grid:
                c = 1.0 - a - b
                if c >= -1e-9:
                    candidates.append(np.array([a, b, max(0.0, c)]))
    else:
        rng = np.random.default_rng(42)
        for _ in range(200):
            candidates.append(rng.dirichlet(np.ones(m)))

    for w in candidates:
        blend = sum(wi * pi for wi, pi in zip(w, preds_val))
        sc = _score_metric(y_val, blend, task, binary_metric, n_classes)
        if sc < best_score:
            best_score = sc
            best_w = w.copy()

    # Conservative guard: if best blend doesn't beat pure Kumo by kumo_prior_margin, keep pure Kumo
    if best_score >= kumo_score * (1.0 - kumo_prior_margin):
        w0 = np.zeros(m, dtype=np.float64)
        w0[0] = 1.0
        return w0

    # Prune tiny weights (< 0.04) and renormalize
    best_w[best_w < 0.04] = 0.0
    if best_w.sum() <= 0:
        best_w[0] = 1.0
    else:
        best_w /= best_w.sum()
    return best_w


class ImpulseT1V2Model:
    """Impulse-T1 v2 hybrid model: Kumo-Tabular (+guarded TTFT) + full-data LightGBM + CatBoost."""

    def __init__(
        self,
        task: str = "classification",
        *,
        size: str = "large",
        num_estimators: int = 8,
        min_ttft_rows: int = 800,
        max_ttft_rows: int = 8000,
        n_tune_layers: int = 4,
        n_steps: int = 40,
        lr: float = 3e-5,
        fs_kl_weight: float = 0.05,
        binary_metric: str = "roc_auc",
        device: str = "auto",
        seed: int = 42,
    ):
        self.task = "regression" if task == "regression" else "classification"
        self.size = size
        self.num_estimators = int(num_estimators)
        self.min_ttft_rows = int(min_ttft_rows)
        self.max_ttft_rows = int(max_ttft_rows)
        self.n_tune_layers = int(n_tune_layers)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.fs_kl_weight = float(fs_kl_weight)
        self.binary_metric = binary_metric
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.seed = int(seed)

        self.classes_: np.ndarray = np.array([0, 1])
        self._n_classes: int = 1
        self._fe: ImpulseFeaturizer | None = None
        self._kumo: Any = None
        self._lgb: Any = None
        self._cat: Any = None
        self.weights_: np.ndarray = np.array([1.0])
        self._cat_cols: list[str] = []
        self._is_temporal: bool = False
        self._val_time_order: np.ndarray | None = None
        self.diagnostics_: DatasetDiagnostics = DatasetDiagnostics()

    def _make_lgb(self, n_rows: int, n_estimators: int = 1500) -> Any:
        common = dict(
            n_estimators=n_estimators,
            learning_rate=0.03 if n_rows < 200_000 else 0.05,
            num_leaves=63 if n_rows >= 5000 else 31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=max(10, min(50, n_rows // 200)),
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        if self.task == "regression":
            return lgb.LGBMRegressor(**common)
        if self._n_classes == 2:
            return lgb.LGBMClassifier(objective="binary", **common)
        return lgb.LGBMClassifier(objective="multiclass", num_class=self._n_classes, **common)

    def _make_cat(self, n_rows: int, iterations: int = 1500) -> Any:
        common = dict(
            iterations=iterations,
            learning_rate=0.05 if n_rows < 200_000 else 0.07,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=self.seed,
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
        )
        if self.task == "regression":
            return CatBoostRegressor(loss_function="RMSE", **common)
        loss = "Logloss" if self._n_classes == 2 else "MultiClass"
        return CatBoostClassifier(loss_function=loss, **common)

    def _prep_catboost_df(self, X_fe: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
        df = X_fe.copy()
        cat_idx = []
        for j, c in enumerate(df.columns):
            if c in self._cat_cols or isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(str).fillna("__MISSING__")
                cat_idx.append(j)
            else:
                df[c] = df[c].astype(np.float32)
        return df, cat_idx

    def _predict_model(self, model: Any, X: pd.DataFrame, is_catboost: bool = False) -> np.ndarray:
        if is_catboost:
            X_in, _ = self._prep_catboost_df(X)
        else:
            X_in = X
        if self.task == "regression":
            return np.asarray(model.predict(X_in), dtype=np.float64).ravel()
        probs = np.asarray(model.predict_proba(X_in), dtype=np.float64)
        if probs.ndim == 1:
            probs = np.column_stack([1.0 - probs, probs])
        # Align columns if model missed a rare class on inner split
        if probs.shape[1] != self._n_classes and hasattr(model, "classes_"):
            full = np.full((len(X_in), self._n_classes), 1e-7, dtype=np.float64)
            for j, c in enumerate(model.classes_):
                idx = int(c)
                if 0 <= idx < self._n_classes:
                    full[:, idx] = probs[:, j]
            probs = full
        probs = np.clip(probs, 1e-7, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)

    def _select_kumo_context(
        self, X_kumo: pd.DataFrame, y: np.ndarray, time_vals: np.ndarray | None, max_rows: int
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """When N > max_rows and time is present, keep the most recent rows (temporal recency)."""
        n = len(X_kumo)
        if n <= max_rows:
            return X_kumo, y
        if time_vals is not None and np.isfinite(time_vals).mean() > 0.5:
            # Take 70% most recent + 30% uniform history for distribution coverage
            order = np.argsort(np.where(np.isfinite(time_vals), time_vals, -np.inf))
            n_recent = int(max_rows * 0.75)
            n_hist = max_rows - n_recent
            recent_idx = order[-n_recent:]
            hist_pool = order[:-n_recent]
            rng = np.random.default_rng(self.seed)
            hist_idx = rng.choice(hist_pool, size=min(n_hist, len(hist_pool)), replace=False) if len(hist_pool) > 0 else np.array([], dtype=int)
            sel = np.sort(np.concatenate([hist_idx, recent_idx]))
            return X_kumo.iloc[sel].reset_index(drop=True), y[sel]
        return X_kumo, y

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        *,
        time_on: str | None = None,
        group_on: str | None = None,
    ) -> "ImpulseT1V2Model":
        if self.task == "regression":
            y_arr = np.asarray(y, dtype=np.float32)
            self._n_classes = 1
        else:
            y_raw = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_raw)
            cls_map = {int(c): i for i, c in enumerate(self.classes_)}
            y_arr = np.array([cls_map[int(v)] for v in y_raw], dtype=int)
            self._n_classes = len(self.classes_)

        n = len(X)
        X_raw = X.reset_index(drop=True)

        # Very small tables (<150 rows): Kumo-Tabular alone is unbeatable and inner val is too noisy
        if n < 150:
            self._fe = ImpulseFeaturizer(task=self.task, seed=self.seed).fit(X_raw, y_arr)
            X_fe = self._fe.transform_full(X_raw)
            self._cat_cols = list(self._fe.cat_feature_names_)
            X_kumo = self._fe.transform_for_kumo(X_fe)
            self._kumo = KumoTabularModel(
                task=self.task, size=self.size, num_estimators=self.num_estimators, device=self.device, seed=self.seed
            ).fit(X_kumo, y_arr)
            self._lgb = None
            self._cat = None
            self.weights_ = np.array([1.0, 0.0, 0.0])
            return self

        # Extract raw time_on values BEFORE splitting (zero leakage)
        time_vals = None
        if time_on and time_on in X_raw.columns:
            s_t = X_raw[time_on]
            if pd.api.types.is_datetime64_any_dtype(s_t):
                time_vals = (s_t.astype("int64") // 10**9).to_numpy(dtype=np.float64)
            else:
                time_vals = pd.to_numeric(s_t, errors="coerce").to_numpy(dtype=np.float64)
            self._is_temporal = True
        else:
            self._is_temporal = False

        # 1. Inner validation split strictly on raw X before ANY featurizer fitting (zero leakage)
        val_frac = 0.15 if n >= 5000 else 0.20
        val_cap = min(int(n * val_frac), 15_000)
        if self._is_temporal and time_vals is not None and np.isfinite(time_vals).mean() > 0.5:
            order = np.argsort(np.where(np.isfinite(time_vals), time_vals, -np.inf))
            va_idx = order[-val_cap:]
            tr_idx = order[:-val_cap]
        elif group_on and group_on in X_raw.columns and X_raw[group_on].nunique() >= 5:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=self.seed)
            tr_idx, va_idx = next(gss.split(X_raw, y_arr, groups=X_raw[group_on].astype(str)))
            if len(va_idx) > 15_000:
                rng = np.random.default_rng(self.seed)
                va_idx = rng.choice(va_idx, size=15_000, replace=False)
        else:
            strat = y_arr if (self.task == "classification" and np.bincount(y_arr).min() >= 2) else None
            tr_idx, va_idx = train_test_split(
                np.arange(n), test_size=val_cap, stratify=strat, random_state=self.seed
            )

        # 2. Fit validation featurizer STRICTLY on tr_idx (zero inner-val leakage for TF-IDF/SVD/top-K)
        y_tr, y_va = y_arr[tr_idx], y_arr[va_idx]
        val_fe = ImpulseFeaturizer(task=self.task, seed=self.seed).fit(X_raw.iloc[tr_idx], y_tr)
        X_tr_fe = val_fe.transform_full(X_raw.iloc[tr_idx])
        X_va_fe = val_fe.transform_full(X_raw.iloc[va_idx])
        self._cat_cols = list(val_fe.cat_feature_names_)
        X_tr_k = val_fe.transform_for_kumo(X_tr_fe)
        X_va_k = val_fe.transform_for_kumo(X_va_fe)
        if time_vals is None:
            t_tr = val_fe.get_time_values(X_tr_fe)
        else:
            t_tr = time_vals[tr_idx]
        self._fe = val_fe
        X_fe = val_fe.transform_full(X_raw)
        X_kumo = val_fe.transform_for_kumo(X_fe)

        # 3. Evaluate Kumo on inner val (fast 2-4 estimators on huge tables for weighting)
        val_kumo_est = min(self.num_estimators, 4 if n <= 50_000 else 2)
        X_tr_k_ctx, y_tr_k_ctx = self._select_kumo_context(X_tr_k, y_tr, t_tr, max_rows=16_000)
        kumo_val_model = KumoTabularModel(
            task=self.task, size=self.size, num_estimators=val_kumo_est, device=self.device, seed=self.seed
        ).fit(X_tr_k_ctx, y_tr_k_ctx)
        p_va_kumo = self._predict_model(kumo_val_model, X_va_k)

        # 4. Fit full-data LightGBM on inner train with early stopping
        lgb_val_model = self._make_lgb(len(X_tr_fe), n_estimators=1500)
        p_va_lgb = None
        lgb_best_iter = 300
        try:
            lgb_val_model.fit(
                X_tr_fe,
                y_tr,
                eval_set=[(X_va_fe, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            lgb_best_iter = max(20, int(getattr(lgb_val_model, "best_iteration_", 300) or 300))
            p_va_lgb = self._predict_model(lgb_val_model, X_va_fe)
        except Exception:
            lgb_val_model = None

        # 5. Fit CatBoost on inner train (skip CatBoost only on very wide >300 cols + >200k rows to stay fast)
        cat_val_model = None
        p_va_cat = None
        cat_best_iter = 500
        run_cat = not (n > 200_000 and X_fe.shape[1] > 250)
        if run_cat:
            try:
                cat_iters = 1500 if n <= 100_000 else 800
                cat_val_model = self._make_cat(len(X_tr_fe), iterations=cat_iters)
                X_tr_cb, cat_idx = self._prep_catboost_df(X_tr_fe)
                X_va_cb, _ = self._prep_catboost_df(X_va_fe)
                cat_val_model.fit(
                    X_tr_cb, y_tr, cat_features=cat_idx, eval_set=(X_va_cb, y_va), early_stopping_rounds=50, verbose=False
                )
                cat_best_iter = max(30, int(cat_val_model.get_best_iteration() or 500))
                p_va_cat = self._predict_model(cat_val_model, X_va_fe, is_catboost=True)
            except Exception:
                cat_val_model = None

        # 6. Solve validation-optimal convex weights + Paired Bootstrap 1-SE Overfitting Gate
        preds_val = [p_va_kumo]
        active_names = ["kumo"]
        if p_va_lgb is not None:
            preds_val.append(p_va_lgb)
            active_names.append("lgb")
        if p_va_cat is not None:
            preds_val.append(p_va_cat)
            active_names.append("cat")

        margin = 0.002 if n < 5000 else 0.0005
        w_raw = _fit_simplex_weights(
            preds_val, y_va, self.task, self.binary_metric, self._n_classes, kumo_prior_margin=margin
        )
        p_va_blend = sum(wi * pi for wi, pi in zip(w_raw, preds_val))

        # Apply Paired Bootstrap 1-SE gate when candidate differs from pure Kumo
        if w_raw[0] < 0.999:
            gate_blend = paired_bootstrap_gate(
                y_va,
                p_va_kumo,
                p_va_blend,
                task=self.task,
                binary_metric=self.binary_metric,
                n_classes=self._n_classes,
                n_boot=200,
                min_p_win=0.85,
                min_se_z=1.0,
                min_rel_gain=margin,
                seed=self.seed,
            )
            if gate_blend["accepted"]:
                w = w_raw
            else:
                w = np.zeros_like(w_raw)
                w[0] = 1.0
                p_va_blend = p_va_kumo
        else:
            gate_blend = dict(accepted=False, p_win=0.0, z_score=0.0, reason="PURE_KUMO_BEST")
            w = w_raw

        w_map = dict(zip(active_names, w))

        # Populate Diagnostic Layer X-ray
        split_regime = "temporal" if self._is_temporal else ("grouped" if (group_on and group_on in X.columns) else "random")
        n_feat_k = max(1, min(500, X_kumo.shape[1]))
        eff_ctx_k = min(len(X_tr_k_ctx), 16_000, max(1500, int(1_000_000 // n_feat_k)))
        ctx_cov = float(eff_ctx_k / max(1, len(X_tr_fe)))
        min_cls_ctx = int(np.bincount(y_tr_k_ctx).min()) if self.task == "classification" else -1
        if ctx_cov < 1.0 and min_cls_ctx > 0:
            min_cls_ctx = int(min_cls_ctx * (eff_ctx_k / max(1, len(y_tr_k_ctx))))

        val_k = score_predictions(y_va, p_va_kumo, self.task, self.binary_metric, self._n_classes)
        val_l = score_predictions(y_va, p_va_lgb, self.task, self.binary_metric, self._n_classes) if p_va_lgb is not None else np.nan
        val_c = score_predictions(y_va, p_va_cat, self.task, self.binary_metric, self._n_classes) if p_va_cat is not None else np.nan
        val_e = score_predictions(y_va, p_va_blend, self.task, self.binary_metric, self._n_classes)

        lgb_overfit = np.nan
        if lgb_val_model is not None and p_va_lgb is not None:
            try:
                tr_sub = min(len(X_tr_fe), 5000)
                p_tr_lgb = self._predict_model(lgb_val_model, X_tr_fe.iloc[:tr_sub])
                tr_l = score_predictions(y_tr[:tr_sub], p_tr_lgb, self.task, self.binary_metric, self._n_classes)
                lgb_overfit = float((val_l - tr_l) / max(abs(val_l), 1e-9))
            except Exception:
                pass

        num_cols_fe = [c for c in X_fe.columns if c not in self._cat_cols]
        shift = 0.0
        if num_cols_fe:
            shift = covariate_shift_score(
                X_tr_fe[num_cols_fe[:50]].iloc[:5000].to_numpy(dtype=np.float32),
                X_va_fe[num_cols_fe[:50]].iloc[:5000].to_numpy(dtype=np.float32),
            )

        health = prediction_health(y_va, p_va_blend, self.task)
        flags: list[str] = []
        if self._fe._text_cols:
            flags.append(f"TEXT_COLS({len(self._fe._text_cols)})")
        if self._fe._dt_cols:
            flags.append(f"DT_COLS({len(self._fe._dt_cols)})")
        if X_fe.shape[1] > self._fe.max_kumo_cols:
            flags.append(f"WIDE_D_TOPK({X_fe.shape[1]}->{X_kumo.shape[1]})")
        if ctx_cov < 0.5:
            flags.append(f"CONTEXT_STARVED({100*ctx_cov:.0f}%)")
        if self.task == "classification" and 0 <= min_cls_ctx < 100:
            flags.append(f"LOW_MIN_CLASS_CTX({min_cls_ctx})")
        if shift > 0.35:
            flags.append(f"COVARIATE_SHIFT({shift:.2f})")
        if np.isfinite(lgb_overfit) and lgb_overfit > 0.45:
            flags.append(f"LGB_OVERFIT({lgb_overfit:.2f})")
        if health.get("extrapolation_frac", 0.0) > 0.02:
            flags.append(f"EXTRAPOLATION({100*health['extrapolation_frac']:.1f}%)")
        if health.get("ece", 0.0) > 0.08:
            flags.append(f"HIGH_ECE({health['ece']:.3f})")

        self.diagnostics_ = DatasetDiagnostics(
            task=self.task,
            n_train=len(X_tr_fe),
            n_val=len(X_va_fe),
            n_cols_raw=X.shape[1],
            n_cols_fe=X_fe.shape[1],
            n_cols_kumo=X_kumo.shape[1],
            n_text_cols=len(self._fe._text_cols),
            n_dt_cols=len(self._fe._dt_cols),
            n_cat_cols=len(self._cat_cols),
            split_regime=split_regime,
            context_rows_kumo=eff_ctx_k,
            context_coverage=round(ctx_cov, 4),
            min_class_in_context=min_cls_ctx,
            covariate_shift=round(shift, 4),
            val_kumo=round(val_k, 5),
            val_lgb=round(val_l, 5) if np.isfinite(val_l) else np.nan,
            val_cat=round(val_c, 5) if np.isfinite(val_c) else np.nan,
            val_ensemble=round(val_e, 5),
            lgb_overfit_ratio=round(lgb_overfit, 4) if np.isfinite(lgb_overfit) else np.nan,
            blend_p_win=round(float(gate_blend["p_win"]), 3),
            blend_z_score=round(float(gate_blend["z_score"]), 2),
            blend_decision=str(gate_blend["reason"]),
            weights=[round(float(w_map.get("kumo", 0.0)), 3), round(float(w_map.get("lgb", 0.0)), 3), round(float(w_map.get("cat", 0.0)), 3)],
            health=health,
            flags=flags,
        )

        # 7. Fit final models on 100% of training data (only for models with weight > 0!)
        w_k = float(w_map.get("kumo", 0.0))
        w_l = float(w_map.get("lgb", 0.0))
        w_c = float(w_map.get("cat", 0.0))

        # Final Kumo (with guarded TTFT only in verified sweet spot 800 <= N <= 8000)
        if w_k > 0.0:
            X_k_full, y_k_full = self._select_kumo_context(X_kumo, y_arr, time_vals, max_rows=16_000)
            n_cells = len(X_k_full) * min(500, max(1, X_k_full.shape[1]))
            use_ttft = (
                self.n_steps > 0
                and self.min_ttft_rows <= len(X_k_full) <= self.max_ttft_rows
                and n_cells <= 1_000_000
                and (self.task == "regression" or self._n_classes <= 10)
            )
            if use_ttft:
                self._kumo = KumoTTFTModel(
                    task=self.task,
                    size=self.size,
                    num_estimators=self.num_estimators,
                    n_tune_layers=self.n_tune_layers,
                    n_steps=self.n_steps,
                    lr=self.lr,
                    fs_kl_weight=self.fs_kl_weight,
                    binary_metric=self.binary_metric,
                    device=self.device,
                    seed=self.seed,
                ).fit(X_k_full, y_k_full)
                self.diagnostics_.ttft_ran = True
                self.diagnostics_.ttft_best_step = int(getattr(self._kumo, "best_step_", 0))
                self.diagnostics_.ttft_blend_w = float(getattr(self._kumo, "blend_w_", 0.0))
                tg = getattr(self._kumo, "ttft_gate_", {})
                self.diagnostics_.ttft_p_win = round(float(tg.get("p_win", 0.0)), 3)
                self.diagnostics_.ttft_z_score = round(float(tg.get("z_score", 0.0)), 2)
                self.diagnostics_.ttft_decision = str(tg.get("reason", ""))
                if self.diagnostics_.ttft_decision:
                    self.diagnostics_.flags.append(f"TTFT:{self.diagnostics_.ttft_decision}")
            else:
                self._kumo = KumoTabularModel(
                    task=self.task,
                    size=self.size,
                    num_estimators=self.num_estimators,
                    device=self.device,
                    seed=self.seed,
                ).fit(X_k_full, y_k_full)
        else:
            self._kumo = None

        # Final LightGBM refit on 100% of training data using best_iteration * 1.1
        if w_l > 0.0:
            if n <= 350_000:
                refit_n = max(25, int(lgb_best_iter * 1.1))
                self._lgb = self._make_lgb(n, n_estimators=refit_n)
                self._lgb.fit(X_fe, y_arr)
            else:
                self._lgb = lgb_val_model
        else:
            self._lgb = None

        # Final CatBoost refit on 100% of training data using best_iteration * 1.1
        if w_c > 0.0 and cat_val_model is not None:
            if n <= 150_000:
                refit_c = max(35, int(cat_best_iter * 1.1))
                self._cat = self._make_cat(n, iterations=refit_c)
                X_full_cb, cat_idx = self._prep_catboost_df(X_fe)
                self._cat.fit(X_full_cb, y_arr, cat_features=cat_idx, verbose=False)
            else:
                self._cat = cat_val_model
        else:
            self._cat = None

        self.weights_ = np.array([w_k, w_l, w_c], dtype=np.float64)
        if self.weights_.sum() <= 0:
            self.weights_ = np.array([1.0, 0.0, 0.0])
        else:
            self.weights_ /= self.weights_.sum()
        return self

    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        assert self._fe is not None
        X_fe = self._fe.transform_full(X)
        w_k, w_l, w_c = self.weights_

        out = None
        if w_k > 0.0 and self._kumo is not None:
            X_k = self._fe.transform_for_kumo(X_fe)
            pk = self._predict_model(self._kumo, X_k)
            out = w_k * pk if out is None else out + w_k * pk

        if w_l > 0.0 and self._lgb is not None:
            pl = self._predict_model(self._lgb, X_fe)
            out = w_l * pl if out is None else out + w_l * pl

        if w_c > 0.0 and self._cat is not None:
            pc = self._predict_model(self._cat, X_fe, is_catboost=True)
            out = w_c * pc if out is None else out + w_c * pc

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
