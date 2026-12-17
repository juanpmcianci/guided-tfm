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

        # Skip TTFT gradient loop on huge tables (>max_ttft_rows) to keep runtime fast; uses full frozen Kumo
        eff_steps = self.n_steps if len(X_df) <= self.max_ttft_rows else 0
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


ImpulseT1ExecModel = ImpulseKumoTTFTExecModel

