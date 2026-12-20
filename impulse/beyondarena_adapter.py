"""Official TabArena / BeyondArena AbstractExecModel wrapper for Impulse (Kumo-TTFT v2).

Commercially shippable (NVIDIA Kumo-Tabular OpenMDW-1.1 + Apache-2.0 wrapper):
  - Uses AutoGluon's official AutoMLPipelineFeatureGenerator (preprocess_data=True).
  - Applies Function-Space Regularized Per-Dataset TTFT (KumoTTFTModel) on CUDA/MPS/CPU
    with task-aligned early stopping (ROC-AUC for binary, log-loss for multiclass, RMSE
    for regression) and exact w=0 fallback to frozen Kumo-Tabular.
  - Respects large-N memory budgets gracefully and cleans up GPU memory after every task.
"""

from __future__ import annotations

import gc
import numpy as np
import pandas as pd
import torch
from tabarena.benchmark.exec_models.base import AbstractExecModel

from impulse.ttft import KumoTTFTModel


def _cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


class ImpulseKumoTTFTExecModel(AbstractExecModel):
    """Impulse: NVIDIA Kumo-Tabular (OpenMDW-1.1) + Function-Space Regularized TTFT v2."""

    preprocess_data = True
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        size: str = "large",
        num_estimators: int = 8,
        n_tune_layers: int = 4,
        n_steps: int = 40,
        eval_every: int = 5,
        patience: int = 3,
        lr: float = 3e-5,
        fs_kl_weight: float = 0.05,
        max_ttft_rows: int = 8000,
        device: str = "auto",
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.size = size
        self.num_estimators = int(num_estimators)
        self.n_tune_layers = int(n_tune_layers)
        self.n_steps = int(n_steps)
        self.eval_every = int(eval_every)
        self.patience = int(patience)
        self.lr = float(lr)
        self.fs_kl_weight = float(fs_kl_weight)
        self.max_ttft_rows = int(max_ttft_rows)
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.seed = int(seed)
        self._model: KumoTTFTModel | None = None
        self._task = "regression"
        self._n_classes = 1

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        self._task = "regression" if self.problem_type == "regression" else "classification"
        X_df = X.reset_index(drop=True)
        y_arr = y.to_numpy(dtype=np.float32) if self._task == "regression" else y.to_numpy(dtype=int)
        self._n_classes = 1 if self._task == "regression" else int(np.max(y_arr) + 1)

        metric_name = getattr(self.eval_metric, "name", str(self.eval_metric)).lower()
        bin_metric = "roc_auc" if ("roc_auc" in metric_name and self._n_classes == 2) else "log_loss"

        # Skip TTFT gradient loop on huge or very wide tables to keep memory & runtime bounded; uses full frozen Kumo
        n_cells = len(X_df) * min(500, max(1, X_df.shape[1]))
        eff_steps = self.n_steps if (len(X_df) <= self.max_ttft_rows and n_cells <= 1_000_000) else 0
        self._model = KumoTTFTModel(
            task=self._task,
            size=self.size,
            num_estimators=self.num_estimators,
            n_tune_layers=self.n_tune_layers,
            n_steps=eff_steps,
            eval_every=self.eval_every,
            patience=self.patience,
            lr=self.lr,
            fs_kl_weight=self.fs_kl_weight,
            binary_metric=bin_metric,
            device=self.device,
            seed=self.seed,
        ).fit(X_df, y_arr)
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        out = self._model.predict(X.reset_index(drop=True))
        return pd.Series(out, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        full = np.full((len(probs), self._n_classes), 1e-7, dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            if 0 <= int(c) < self._n_classes:
                full[:, int(c)] = probs[:, j]
        full = np.clip(full, 1e-7, 1.0)
        full /= full.sum(axis=1, keepdims=True)
        return pd.DataFrame(full, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        out = self._model.predict(X.reset_index(drop=True))
        return pd.Series(out, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        full = np.full((len(probs), self._n_classes), 1e-7, dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            if 0 <= int(c) < self._n_classes:
                full[:, int(c)] = probs[:, j]
        full = np.clip(full, 1e-7, 1.0)
        full /= full.sum(axis=1, keepdims=True)
        return pd.DataFrame(full, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)


ImpulseT1ExecModel = ImpulseKumoTTFTExecModel


class ImpulseT1V2ExecModel(AbstractExecModel):
    """Impulse-T1 v2: Raw-data inductive featurizer + Kumo-Tabular (+TTFT) + LightGBM + CatBoost hybrid."""

    preprocess_data = False
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        size: str = "large",
        num_estimators: int = 8,
        min_ttft_rows: int = 800,
        max_ttft_rows: int = 8000,
        n_tune_layers: int = 4,
        n_steps: int = 40,
        lr: float = 3e-5,
        fs_kl_weight: float = 0.05,
        diag_dir: str | None = None,
        device: str = "auto",
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.size = size
        self.num_estimators = int(num_estimators)
        self.min_ttft_rows = int(min_ttft_rows)
        self.max_ttft_rows = int(max_ttft_rows)
        self.n_tune_layers = int(n_tune_layers)
        self.n_steps = int(n_steps)
        self.lr = float(lr)
        self.fs_kl_weight = float(fs_kl_weight)
        self.diag_dir = diag_dir
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.seed = int(seed)
        self._model = None
        self._task = "regression"
        self._n_classes = 1

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        from impulse.engine_v2 import ImpulseT1V2Model

        self._task = "regression" if self.problem_type == "regression" else "classification"
        X_df = X.reset_index(drop=True)
        y_arr = y.to_numpy(dtype=np.float32) if self._task == "regression" else y.to_numpy(dtype=int)
        self._n_classes = 1 if self._task == "regression" else int(np.max(y_arr) + 1)

        metric_name = getattr(self.eval_metric, "name", str(self.eval_metric)).lower()
        bin_metric = "roc_auc" if ("roc_auc" in metric_name and self._n_classes == 2) else "log_loss"

        vmeta = getattr(self, "validation_metadata", None)
        time_on = getattr(vmeta, "time_on", None) if vmeta is not None else None
        group_on = getattr(vmeta, "group_on", None) if vmeta is not None else None

        self._model = ImpulseT1V2Model(
            task=self._task,
            size=self.size,
            num_estimators=self.num_estimators,
            min_ttft_rows=self.min_ttft_rows,
            max_ttft_rows=self.max_ttft_rows,
            n_tune_layers=self.n_tune_layers,
            n_steps=self.n_steps,
            lr=self.lr,
            fs_kl_weight=self.fs_kl_weight,
            binary_metric=bin_metric,
            device=self.device,
            seed=self.seed,
        ).fit(X_df, y_arr, time_on=time_on, group_on=group_on)
        d = self._model.diagnostics_
        ds_name = str(getattr(self, "name", "")) or f"n{len(X_df)}_d{X_df.shape[1]}"
        d.dataset_name = ds_name
        print(
            f"[Diag] n={d.n_train} d={d.n_cols_raw}->{d.n_cols_fe}(kumo:{d.n_cols_kumo}) "
            f"ctx={100*d.context_coverage:.0f}% | val(kumo={d.val_kumo}, lgb={d.val_lgb}, cat={d.val_cat}, ens={d.val_ensemble}) "
            f"| w={d.weights} blend={d.blend_decision}(p={d.blend_p_win},z={d.blend_z_score}) | flags={d.flags}",
            flush=True,
        )
        if self.diag_dir:
            from pathlib import Path
            import time as _time
            out_p = Path(self.diag_dir) / f"diag_{len(X_df)}_{X_df.shape[1]}_{int(_time.time()*1000)%100000}.json"
            d.save_json(out_p)
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        out = self._model.predict(X.reset_index(drop=True))
        return pd.Series(out, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        full = np.full((len(probs), self._n_classes), 1e-7, dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            if 0 <= int(c) < self._n_classes:
                full[:, int(c)] = probs[:, j]
        full = np.clip(full, 1e-7, 1.0)
        full /= full.sum(axis=1, keepdims=True)
        return pd.DataFrame(full, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        out = self._model.predict(X.reset_index(drop=True))
        return pd.Series(out, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        full = np.full((len(probs), self._n_classes), 1e-7, dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            if 0 <= int(c) < self._n_classes:
                full[:, int(c)] = probs[:, j]
        full = np.clip(full, 1e-7, 1.0)
        full /= full.sum(axis=1, keepdims=True)
        return pd.DataFrame(full, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)


class ImpulseT1TrackAExecModel(AbstractExecModel):
    """Impulse-T1 (Track A): Leakage-free K-fold OOF Kumo-Tabular + LightGBM + CatBoost + RealMLP."""

    preprocess_data = False
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        size: str = "large",
        num_estimators: int | None = None,
        n_folds: int = 3,
        use_realmlp: bool = True,
        device: str = "auto",
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.size = size
        self.num_estimators = num_estimators
        self.n_folds = int(n_folds)
        self.use_realmlp = bool(use_realmlp)
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.seed = int(seed)
        self._model = None
        self._task = "regression"
        self._n_classes = 1

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        from impulse.engine_tracka import ImpulseT1TrackAModel

        self._task = "regression" if self.problem_type == "regression" else "classification"
        X_df = X.reset_index(drop=True)
        y_arr = y.to_numpy(dtype=np.float32) if self._task == "regression" else y.to_numpy(dtype=int)
        self._n_classes = 1 if self._task == "regression" else int(np.max(y_arr) + 1)

        metric_name = getattr(self.eval_metric, "name", str(self.eval_metric)).lower()
        bin_metric = "roc_auc" if ("roc_auc" in metric_name and self._n_classes == 2) else "log_loss"

        vmeta = getattr(self, "validation_metadata", None)
        time_on = getattr(vmeta, "time_on", None) if vmeta is not None else None
        group_on = getattr(vmeta, "group_on", None) if vmeta is not None else None

        self._model = ImpulseT1TrackAModel(
            task=self._task,
            size=self.size,
            num_estimators=self.num_estimators,
            n_folds=self.n_folds,
            use_realmlp=self.use_realmlp,
            binary_metric=bin_metric,
            device=self.device,
            seed=self.seed,
        ).fit(X_df, y_arr, time_on=time_on, group_on=group_on)
        print(f"[Impulse-T1 TrackA] {self._model.summary_}", flush=True)
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        out = self._model.predict(X.reset_index(drop=True))
        return pd.Series(out, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        full = np.full((len(probs), self._n_classes), 1e-7, dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            if 0 <= int(c) < self._n_classes:
                full[:, int(c)] = probs[:, j]
        full = np.clip(full, 1e-7, 1.0)
        full /= full.sum(axis=1, keepdims=True)
        return pd.DataFrame(full, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)


class ImpulseT1V3ExecModel(AbstractExecModel):
    """Impulse-T1 v3: Overfitting-guarded multi-TFM (Kumo + LightPFN-2 + TabICLv2) + multi-config portfolio."""

    preprocess_data = False
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        size: str = "large",
        num_estimators: int | None = None,
        n_folds: int = 3,
        use_multi_tfm: bool = True,
        use_realmlp: bool = True,
        device: str = "auto",
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.size = size
        self.num_estimators = num_estimators
        self.n_folds = int(n_folds)
        self.use_multi_tfm = bool(use_multi_tfm)
        self.use_realmlp = bool(use_realmlp)
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = device
        self.seed = int(seed)
        self._model = None
        self._task = "regression"
        self._n_classes = 1

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        from impulse.engine_v3 import ImpulseT1V3Model

        self._task = "regression" if self.problem_type == "regression" else "classification"
        X_df = X.reset_index(drop=True)
        y_arr = y.to_numpy(dtype=np.float32) if self._task == "regression" else y.to_numpy(dtype=int)
        self._n_classes = 1 if self._task == "regression" else int(np.max(y_arr) + 1)

        metric_name = getattr(self.eval_metric, "name", str(self.eval_metric)).lower()
        bin_metric = "roc_auc" if ("roc_auc" in metric_name and self._n_classes == 2) else "log_loss"

        vmeta = getattr(self, "validation_metadata", None)
        time_on = getattr(vmeta, "time_on", None) if vmeta is not None else None
        group_on = getattr(vmeta, "group_on", None) if vmeta is not None else None

        self._model = ImpulseT1V3Model(
            task=self._task,
            size=self.size,
            num_estimators=self.num_estimators,
            n_folds=self.n_folds,
            use_multi_tfm=self.use_multi_tfm,
            use_realmlp=self.use_realmlp,
            binary_metric=bin_metric,
            device=self.device,
            seed=self.seed,
        ).fit(X_df, y_arr, time_on=time_on, group_on=group_on)
        print(f"[Impulse-T1 v3] {self._model.summary_}", flush=True)
        _cleanup(self.device)

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        assert self._model is not None
        out = self._model.predict(X.reset_index(drop=True))
        return pd.Series(out, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._model is not None
        probs = self._model.predict_proba(X.reset_index(drop=True))
        full = np.full((len(probs), self._n_classes), 1e-7, dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            if 0 <= int(c) < self._n_classes:
                full[:, int(c)] = probs[:, j]
        full = np.clip(full, 1e-7, 1.0)
        full /= full.sum(axis=1, keepdims=True)
        return pd.DataFrame(full, index=X.index, columns=list(range(self._n_classes)))

    def cleanup(self):
        self._model = None
        _cleanup(self.device)


