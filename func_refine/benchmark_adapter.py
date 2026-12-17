"""Official TabArena / BeyondArena AbstractExecModel wrappers (Section 8, E5).

Two strictly separated tracks:
  1. ``FuncRefineTFMExecModel`` (Model track / Main ICML method):
     Official AutoMLPipelineFeatureGenerator preprocessing (preprocess_data=True) +
     K-fold bagged frozen native TabICLv2 + Adaptive Function-Space Bayesian Refinement
     (EB-MKL GP on K0+K1+K2+K3[+K4] for regression; Offset-Logit MAP + Temperature Scaling
     for classification) with strictly nested-OOF shrinkage & exact alpha=0 abstention.
  2. ``FuncRefineSystemExecModel`` (System track):
     Multi-prior functional refinement combining K-fold bagged frozen TabICLv2 + tuned
     LightGBM + Ridge/Logistic + ExtraTrees with nested-OOF optimal prior weighting and
     adaptive function-space residual refinement + safe fallback.
"""

from __future__ import annotations

import gc
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedShuffleSplit

from tabarena.benchmark.exec_models.base import AbstractExecModel

from func_refine.base import LightGBMBase, NativeTabICLBase, RidgeBase
from func_refine.classification import _logits_to_probs, _probs_to_logits
from func_refine.cross_fitted import CrossFittedFuncRefineClassifier, CrossFittedFuncRefineRegressor
from func_refine.preprocessing import SupportPreprocessor
from func_refine.splits import make_sc_splits


def _cleanup(device: str) -> None:
    gc.collect()
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _row_caps_for_device(device: str, n_tr: int, d_in: int) -> tuple[int, int]:
    """Return (max_rows_oof, max_rows_full) tailored to device VRAM.

    On CUDA GPUs (TabArena/BeyondArena official cluster), allow full context up to 100k rows
    (matching official TA-TabICLv2) so large datasets never suffer MPS subsampling loss.
    """
    if device == "cuda":
        if d_in > 400:
            return 8_000, 16_000
        return 50_000, 100_000
    # Apple Silicon MPS / CPU conservative memory bounds
    if d_in > 400:
        return 2_000, 4_000
    if d_in > 120:
        return 3_000, 5_000
    if n_tr > 20_000:
        return 6_000, 12_000
    return 16_000, 20_000


def _extract_split_kwargs(X: pd.DataFrame, validation_metadata) -> tuple[str, np.ndarray | None, np.ndarray | None]:
    """Read lawful group/temporal split metadata from TabArena ValidationMetadata if available."""
    if validation_metadata is None:
        return "iid", None, None
    time_on = getattr(validation_metadata, "time_on", None)
    if time_on and isinstance(time_on, str) and time_on in X.columns:
        ts = pd.to_numeric(X[time_on], errors="coerce").to_numpy()
        if np.isfinite(ts).all() and len(np.unique(ts)) > 4:
            return "temporal", None, ts
    group_on = getattr(validation_metadata, "group_on", None)
    if group_on:
        col = group_on[0] if isinstance(group_on, list) else group_on
        if isinstance(col, str) and col in X.columns:
            g = X[col].astype(str).to_numpy()
            if len(np.unique(g)) >= 3:
                return "group", g, None
    return "iid", None, None


class _AdaptiveTabICLBase(NativeTabICLBase):
    """NativeTabICLBase with row-cap subsampling and support-only top-k feature selection for wide tables."""

    def __init__(self, task: str, *, max_rows: int = 25_000, max_cols: int = 256, **kwargs):
        super().__init__(task=task, **kwargs)
        self.max_rows = int(max_rows)
        self.max_cols = int(max_cols)
        self._selected_cols: list | np.ndarray | None = None

    def _slice_cols(self, X):
        if self._selected_cols is None:
            return X
        if isinstance(X, pd.DataFrame):
            return X[self._selected_cols]
        return X[:, self._selected_cols]

    def fit(self, X, y: np.ndarray) -> "_AdaptiveTabICLBase":
        n = len(X)
        y_arr = np.asarray(y)
        # Support-only feature selection for very wide tables (d > max_cols) to keep MPS fast & OOM-free
        d = X.shape[1]
        if d > self.max_cols:
            prep = SupportPreprocessor()
            X_num = prep.fit_transform(X)
            lgb_fs = (
                lgb.LGBMRegressor(n_estimators=50, num_leaves=15, random_state=self.random_state, n_jobs=4, verbose=-1)
                if self.task == "regression"
                else lgb.LGBMClassifier(n_estimators=50, num_leaves=15, random_state=self.random_state, n_jobs=4, verbose=-1)
            )
            lgb_fs.fit(X_num, y_arr)
            imp = lgb_fs.booster_.feature_importance(importance_type="gain")
            # Tie-break zero-gain features by variance
            score = imp + 1e-9 * np.var(X_num, axis=0)
            top_idx = np.sort(np.argsort(-score)[: self.max_cols])
            self._selected_cols = list(X.columns[top_idx]) if isinstance(X, pd.DataFrame) else top_idx
            X = self._slice_cols(X)
        else:
            self._selected_cols = None

        if n > self.max_rows:
            rng = np.random.default_rng(self.random_state)
            if self.task != "regression":
                counts = np.bincount(y_arr.astype(int))
                if counts[counts > 0].min() >= 2:
                    sp = StratifiedShuffleSplit(n_splits=1, train_size=self.max_rows, random_state=self.random_state)
                    keep, _ = next(sp.split(np.zeros(n), y_arr.astype(int)))
                else:
                    keep = rng.choice(n, size=self.max_rows, replace=False)
            else:
                keep = rng.choice(n, size=self.max_rows, replace=False)
            X = X.iloc[keep].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X[keep]
            y = y_arr[keep]
        return super().fit(X, y)

    def predict(self, X, chunk_size: int = 2048) -> np.ndarray:
        return super().predict(self._slice_cols(X), chunk_size=chunk_size)

    def predict_proba(self, X, chunk_size: int = 2048) -> np.ndarray:
        return super().predict_proba(self._slice_cols(X), chunk_size=chunk_size)

    def extract_row_embeddings(self, X, max_support_rows: int = 1024, chunk_size: int = 512) -> np.ndarray:
        return super().extract_row_embeddings(self._slice_cols(X), max_support_rows=max_support_rows, chunk_size=chunk_size)


class FuncRefineTFMExecModel(AbstractExecModel):
    """Model Track: Bagged Frozen TabICLv2 + Adaptive Function-Space Bayesian Refinement."""

    preprocess_data = True
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        device: str = "auto",
        n_estimators: int = 8,
        n_bag_folds: int = 5,
        use_k4_embeddings: bool = True,
        max_k4_rows: int = 2500,
        max_exact_n: int = 1024,
        max_exact_clf_n: int = 768,
        min_rel_improve: float = 0.0005,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.device = _resolve_device(device)
        self.n_estimators = int(n_estimators)
        self.n_bag_folds = int(n_bag_folds)
        self.use_k4_embeddings = bool(use_k4_embeddings)
        self.max_k4_rows = int(max_k4_rows)
        self.max_exact_n = int(max_exact_n)
        self.max_exact_clf_n = int(max_exact_clf_n)
        self.min_rel_improve = float(min_rel_improve)
        self.seed = int(seed)
        self._model = None
        self._task = "regression"
        self._n_classes = 1

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        self._task = "regression" if self.problem_type == "regression" else self.problem_type
        X_df = X.reset_index(drop=True)
        n_tr, d_in = X_df.shape

        eff_folds = self.n_bag_folds
        if n_tr > 20_000 or d_in > 120:
            eff_folds = min(eff_folds, 3)
        if n_tr < 20:
            eff_folds = 2
        eff_device = self.device
        eff_batch = 2
        max_rows_oof, max_rows_full = _row_caps_for_device(eff_device, n_tr, d_in)

        # Fast lightweight OOF estimators, full high-capacity estimators for the 100%-context base!
        oof_est = 2 if (n_tr > 4000 or d_in > 80) else min(4, self.n_estimators)
        full_est = max(self.n_estimators, 16) if (n_tr <= 4000 and d_in <= 80) else self.n_estimators

        use_k4 = self.use_k4_embeddings and (n_tr <= self.max_k4_rows) and (d_in <= 128)
        split_type, groups, timestamps = _extract_split_kwargs(X_df, self.validation_metadata)

        def oof_factory(s: int):
            return _AdaptiveTabICLBase(
                task=self._task,
                max_rows=max_rows_oof,
                n_estimators=oof_est,
                batch_size=eff_batch,
                device=eff_device,
                random_state=s,
                allow_auto_download=False,
            )

        def full_factory(s: int):
            return _AdaptiveTabICLBase(
                task=self._task,
                max_rows=max_rows_full,
                n_estimators=full_est,
                batch_size=eff_batch,
                device=eff_device,
                random_state=s,
                allow_auto_download=False,
            )

        if self._task == "regression":
            y_arr = y.to_numpy(dtype=np.float64)
            self._n_classes = 1
            self._model = CrossFittedFuncRefineRegressor(
                oof_factory,
                full_base_factory=full_factory,
                kernel_keys=("K0", "K1", "K2", "K3"),
                use_k4_embeddings=use_k4,
                n_splits=eff_folds,
                split_type=split_type,
                max_exact_n=self.max_exact_n,
                min_rel_improve=self.min_rel_improve,
                seed=self.seed,
            ).fit(X_df, y_arr, groups=groups, timestamps=timestamps)
        else:
            y_arr = y.to_numpy(dtype=int)
            self._n_classes = int(np.max(y_arr) + 1)
            metric_name = getattr(self.eval_metric, "name", str(self.eval_metric))
            eval_m = "roc_auc" if "roc_auc" in str(metric_name).lower() and self._n_classes == 2 else "log_loss"
            self._model = CrossFittedFuncRefineClassifier(
                oof_factory,
                full_base_factory=full_factory,
                kernel_keys=("K0", "K1", "K2", "K3"),
                use_k4_embeddings=use_k4,
                n_splits=eff_folds,
                split_type=split_type,
                max_exact_n=self.max_exact_clf_n,
                min_rel_improve=self.min_rel_improve,
                eval_metric=eval_m,
                seed=self.seed,
            ).fit(X_df, y_arr, n_classes=self._n_classes, groups=groups, timestamps=timestamps)
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        X_df = X.reset_index(drop=True)
        if self._task == "regression":
            out = self._model.predict(X_df)
            return pd.Series(out, index=X.index)
        probs = self._model.predict_proba(X_df)
        return pd.Series(np.argmax(probs, axis=1), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        return pd.DataFrame(probs, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)


class FuncRefineSystemExecModel(AbstractExecModel):
    """System Track: Multi-Prior Functional Refinement (TabICLv2 + LightGBM + ExtraTrees + Ridge + FuncRefine).

    Combines diverse K-fold bagged priors via nested-OOF convex optimization, then applies
    Adaptive Function-Space Bayesian Refinement on the multi-prior residuals with strict
    nested-OOF shrinkage & fallback.
    """

    preprocess_data = True
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        device: str = "auto",
        n_estimators: int = 8,
        n_bag_folds: int = 5,
        max_exact_n: int = 1024,
        max_exact_clf_n: int = 768,
        min_rel_improve: float = 0.0005,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.device = _resolve_device(device)
        self.n_estimators = int(n_estimators)
        self.n_bag_folds = int(n_bag_folds)
        self.max_exact_n = int(max_exact_n)
        self.max_exact_clf_n = int(max_exact_clf_n)
        self.min_rel_improve = float(min_rel_improve)
        self.seed = int(seed)
        self._task = "regression"
        self._n_classes = 1
        self._prior_weights = np.array([1.0, 0.0, 0.0, 0.0])
        self._tabicl_refiner = None
        self._lgb_models: list = []
        self._et_models: list = []
        self._lin_models: list = []
        self._prep_folds: list[SupportPreprocessor] = []

    def _score_clf(self, y_true: np.ndarray, probs: np.ndarray, eval_m: str) -> float:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        p = p / p.sum(axis=1, keepdims=True)
        if eval_m == "roc_auc" and self._n_classes == 2 and len(np.unique(y_true)) == 2:
            return float(1.0 - roc_auc_score(y_true, p[:, 1]))
        return float(log_loss(y_true, p, labels=list(range(self._n_classes))))

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        self._task = "regression" if self.problem_type == "regression" else self.problem_type
        X_df = X.reset_index(drop=True)
        n_tr, d_in = X_df.shape
        eff_folds = min(self.n_bag_folds, 3) if (n_tr > 20_000 or d_in > 120) else self.n_bag_folds
        if n_tr < 20:
            eff_folds = 2
        eff_device = self.device
        eff_batch = 2
        max_rows_oof, max_rows_full = _row_caps_for_device(eff_device, n_tr, d_in)
        oof_est = 2 if (n_tr > 4000 or d_in > 80) else min(4, self.n_estimators)
        full_est = max(self.n_estimators, 16) if (n_tr <= 4000 and d_in <= 80) else self.n_estimators
        split_type, groups, timestamps = _extract_split_kwargs(X_df, self.validation_metadata)

        def oof_factory(s: int):
            return _AdaptiveTabICLBase(
                task=self._task,
                max_rows=max_rows_oof,
                n_estimators=oof_est,
                batch_size=eff_batch,
                device=eff_device,
                random_state=s,
                allow_auto_download=False,
            )

        def full_factory(s: int):
            return _AdaptiveTabICLBase(
                task=self._task,
                max_rows=max_rows_full,
                n_estimators=full_est,
                batch_size=eff_batch,
                device=eff_device,
                random_state=s,
                allow_auto_download=False,
            )

        self._lgb_models, self._et_models, self._lin_models, self._prep_folds = [], [], [], []

        if self._task == "regression":
            y_arr = y.to_numpy(dtype=np.float64)
            self._n_classes = 1
            self._tabicl_refiner = CrossFittedFuncRefineRegressor(
                oof_factory,
                full_base_factory=full_factory,
                kernel_keys=("K0", "K1", "K2", "K3"),
                use_k4_embeddings=(n_tr <= 2500 and d_in <= 128),
                n_splits=eff_folds,
                split_type=split_type,
                max_exact_n=self.max_exact_n,
                min_rel_improve=self.min_rel_improve,
                seed=self.seed,
            ).fit(X_df, y_arr, groups=groups, timestamps=timestamps)

            splits = self._tabicl_refiner.splits_
            assert self._tabicl_refiner.oof_base_ is not None
            oof_ticl = self._tabicl_refiner.oof_base_
            oof_lgb = np.zeros(n_tr, dtype=np.float64)
            oof_et = np.zeros(n_tr, dtype=np.float64)
            oof_lin = np.zeros(n_tr, dtype=np.float64)
            counts = np.zeros(n_tr, dtype=np.int32)

            for sp in splits:
                s_i, c_i = sp.support_idx, sp.calibration_idx
                prep = SupportPreprocessor()
                X_s = prep.fit_transform(X_df.iloc[s_i])
                X_c = prep.transform(X_df.iloc[c_i])
                self._prep_folds.append(prep)

                m_lgb = lgb.LGBMRegressor(
                    n_estimators=300, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                    random_state=self.seed + sp.fold_id, n_jobs=4, verbose=-1
                ).fit(X_s, y_arr[s_i])
                m_et = ExtraTreesRegressor(
                    n_estimators=150, max_features="sqrt", random_state=self.seed + sp.fold_id, n_jobs=4
                ).fit(X_s, y_arr[s_i])
                m_lin = RidgeBase("regression", seed=self.seed + sp.fold_id).fit(X_s, y_arr[s_i])

                self._lgb_models.append(m_lgb)
                self._et_models.append(m_et)
                self._lin_models.append(m_lin)
                oof_lgb[c_i] += m_lgb.predict(X_c)
                oof_et[c_i] += m_et.predict(X_c)
                oof_lin[c_i] += m_lin.predict(X_c)
                counts[c_i] += 1

            vm = counts > 0
            oof_lgb[vm] /= counts[vm]
            oof_et[vm] /= counts[vm]
            oof_lin[vm] /= counts[vm]
            if n_tr < 250:
                self._prior_weights = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                O = np.column_stack([oof_ticl[vm], oof_lgb[vm], oof_et[vm], oof_lin[vm]])
                e0 = np.array([1.0, 0.0, 0.0, 0.0])
                var_y = max(float(np.var(y_arr[vm])), 1e-8)
                res = minimize(
                    lambda w: float(np.mean((y_arr[vm] - O @ w) ** 2)) + 0.002 * var_y * float(np.sum((w - e0) ** 2)),
                    np.array([0.8, 0.12, 0.04, 0.04]),
                    bounds=[(0.0, 1.0)] * 4,
                    constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                )
                w = res.x if res.success else e0
                base_err = float(root_mean_squared_error(y_arr[vm], oof_ticl[vm]))
                ens_err = float(root_mean_squared_error(y_arr[vm], O @ w))
                self._prior_weights = w if ens_err < base_err * 0.995 else e0
        else:
            y_arr = y.to_numpy(dtype=int)
            self._n_classes = int(np.max(y_arr) + 1)
            metric_name = getattr(self.eval_metric, "name", str(self.eval_metric))
            eval_m = "roc_auc" if "roc_auc" in str(metric_name).lower() and self._n_classes == 2 else "log_loss"
            self._eval_m = eval_m
            self._tabicl_refiner = CrossFittedFuncRefineClassifier(
                oof_factory,
                full_base_factory=full_factory,
                kernel_keys=("K0", "K1", "K2", "K3"),
                use_k4_embeddings=(n_tr <= 2500 and d_in <= 128),
                n_splits=eff_folds,
                split_type=split_type,
                max_exact_n=self.max_exact_clf_n,
                min_rel_improve=self.min_rel_improve,
                eval_metric=eval_m,
                seed=self.seed,
            ).fit(X_df, y_arr, n_classes=self._n_classes, groups=groups, timestamps=timestamps)

            splits = self._tabicl_refiner.splits_
            assert self._tabicl_refiner.oof_probs_ is not None
            oof_ticl = self._tabicl_refiner.oof_probs_
            oof_lgb = np.zeros((n_tr, self._n_classes), dtype=np.float64)
            oof_et = np.zeros((n_tr, self._n_classes), dtype=np.float64)
            oof_lin = np.zeros((n_tr, self._n_classes), dtype=np.float64)
            counts = np.zeros(n_tr, dtype=np.int32)

            def _pad_proba(m, X_in):
                p = np.asarray(m.predict_proba(X_in), dtype=np.float64)
                if p.shape[1] != self._n_classes:
                    full = np.full((len(p), self._n_classes), 1e-6, dtype=np.float64)
                    for j, c in enumerate(getattr(m, "classes_", np.arange(p.shape[1]))):
                        if 0 <= int(c) < self._n_classes:
                            full[:, int(c)] = p[:, j]
                    p = full
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
                return p / p.sum(axis=1, keepdims=True)

            for sp in splits:
                s_i, c_i = sp.support_idx, sp.calibration_idx
                prep = SupportPreprocessor()
                X_s = prep.fit_transform(X_df.iloc[s_i])
                X_c = prep.transform(X_df.iloc[c_i])
                self._prep_folds.append(prep)

                m_lgb = lgb.LGBMClassifier(
                    n_estimators=300, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                    random_state=self.seed + sp.fold_id, n_jobs=4, verbose=-1
                ).fit(X_s, y_arr[s_i])
                m_et = ExtraTreesClassifier(
                    n_estimators=150, max_features="sqrt", random_state=self.seed + sp.fold_id, n_jobs=4
                ).fit(X_s, y_arr[s_i])
                m_lin = RidgeBase(self._task, seed=self.seed + sp.fold_id).fit(X_s, y_arr[s_i])

                self._lgb_models.append(m_lgb)
                self._et_models.append(m_et)
                self._lin_models.append(m_lin)
                oof_lgb[c_i] += _pad_proba(m_lgb, X_c)
                oof_et[c_i] += _pad_proba(m_et, X_c)
                oof_lin[c_i] += _pad_proba(m_lin, X_c)
                counts[c_i] += 1

            vm = counts > 0
            oof_lgb[vm] /= counts[vm, None]
            oof_et[vm] /= counts[vm, None]
            oof_lin[vm] /= counts[vm, None]
            self._use_log_blend = False

            if n_tr < 250:
                self._prior_weights = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                e0 = np.array([1.0, 0.0, 0.0, 0.0])
                log_oofs = [np.log(np.clip(o[vm], 1e-6, 1.0)) for o in (oof_ticl, oof_lgb, oof_et, oof_lin)]

                def loss_lin(w: np.ndarray) -> float:
                    p = w[0] * oof_ticl[vm] + w[1] * oof_lgb[vm] + w[2] * oof_et[vm] + w[3] * oof_lin[vm]
                    return self._score_clf(y_arr[vm], p, eval_m) + 0.002 * float(np.sum((w - e0) ** 2))

                def loss_log(w: np.ndarray) -> float:
                    lg = w[0] * log_oofs[0] + w[1] * log_oofs[1] + w[2] * log_oofs[2] + w[3] * log_oofs[3]
                    return self._score_clf(y_arr[vm], softmax(lg, axis=1), eval_m) + 0.002 * float(np.sum((w - e0) ** 2))

                r_lin = minimize(
                    loss_lin, np.array([0.8, 0.12, 0.04, 0.04]),
                    bounds=[(0.0, 1.0)] * 4, constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                )
                r_log = minimize(
                    loss_log, np.array([0.8, 0.12, 0.04, 0.04]),
                    bounds=[(0.0, 1.0)] * 4, constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                )
                w_lin = r_lin.x if r_lin.success else e0
                w_log = r_log.x if r_log.success else e0
                err_lin = self._score_clf(y_arr[vm], w_lin[0] * oof_ticl[vm] + w_lin[1] * oof_lgb[vm] + w_lin[2] * oof_et[vm] + w_lin[3] * oof_lin[vm], eval_m)
                err_log = self._score_clf(y_arr[vm], softmax(w_log[0] * log_oofs[0] + w_log[1] * log_oofs[1] + w_log[2] * log_oofs[2] + w_log[3] * log_oofs[3], axis=1), eval_m)
                base_err = self._score_clf(y_arr[vm], oof_ticl[vm], eval_m)

                if min(err_lin, err_log) < base_err * 0.995:
                    if err_log <= err_lin:
                        self._prior_weights = w_log
                        self._use_log_blend = True
                    else:
                        self._prior_weights = w_lin
                        self._use_log_blend = False
                else:
                    self._prior_weights = e0

        _cleanup(self.device)

    def _predict_internal(self, X: pd.DataFrame) -> np.ndarray:
        assert self._tabicl_refiner is not None
        X_df = X.reset_index(drop=True)
        w = self._prior_weights
        k = len(self._prep_folds)

        if self._task == "regression":
            p_ticl = self._tabicl_refiner.predict(X_df)
            if w[0] >= 0.999:
                return p_ticl
            p_lgb = np.mean([m.predict(prep.transform(X_df)) for m, prep in zip(self._lgb_models, self._prep_folds)], axis=0)
            p_et = np.mean([m.predict(prep.transform(X_df)) for m, prep in zip(self._et_models, self._prep_folds)], axis=0)
            p_lin = np.mean([m.predict(prep.transform(X_df)) for m, prep in zip(self._lin_models, self._prep_folds)], axis=0)
            return w[0] * p_ticl + w[1] * p_lgb + w[2] * p_et + w[3] * p_lin

        p_ticl = self._tabicl_refiner.predict_proba(X_df)
        if w[0] >= 0.999:
            return p_ticl

        def _bag_p(models):
            parts = []
            for m, prep in zip(models, self._prep_folds):
                p = np.asarray(m.predict_proba(prep.transform(X_df)), dtype=np.float64)
                if p.shape[1] != self._n_classes:
                    full = np.full((len(p), self._n_classes), 1e-6, dtype=np.float64)
                    for j, c in enumerate(getattr(m, "classes_", np.arange(p.shape[1]))):
                        if 0 <= int(c) < self._n_classes:
                            full[:, int(c)] = p[:, j]
                    p = full
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
                parts.append(p / p.sum(axis=1, keepdims=True))
            return np.mean(parts, axis=0)

        p_lgb = _bag_p(self._lgb_models)
        p_et = _bag_p(self._et_models)
        p_lin = _bag_p(self._lin_models)
        if getattr(self, "_use_log_blend", False):
            lg = (
                w[0] * np.log(np.clip(p_ticl, 1e-6, 1.0))
                + w[1] * np.log(np.clip(p_lgb, 1e-6, 1.0))
                + w[2] * np.log(np.clip(p_et, 1e-6, 1.0))
                + w[3] * np.log(np.clip(p_lin, 1e-6, 1.0))
            )
            p_out = softmax(lg, axis=1)
        else:
            p_out = w[0] * p_ticl + w[1] * p_lgb + w[2] * p_et + w[3] * p_lin
        p_out = np.clip(p_out, 1e-6, 1.0 - 1e-6)
        return p_out / p_out.sum(axis=1, keepdims=True)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        out = self._predict_internal(X)
        if self._task == "regression":
            return pd.Series(out, index=X.index)
        return pd.Series(np.argmax(out, axis=1), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        probs = self._predict_internal(X)
        return pd.DataFrame(probs, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._tabicl_refiner = None
        self._lgb_models, self._et_models, self._lin_models, self._prep_folds = [], [], [], []
        _cleanup(self.device)
