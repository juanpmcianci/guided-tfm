"""Base predictor adapters: frozen native TabICLv2, Ridge/Logistic, LightGBM, and Zero baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression, RidgeCV

from func_refine.preprocessing import SupportPreprocessor


class BasePredictor(ABC):
    """Uniform interface for a frozen base predictor m_S(x) or p_S(x) fitted strictly on S."""

    classes_: np.ndarray

    @abstractmethod
    def fit(self, X, y: np.ndarray) -> "BasePredictor":
        ...

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError


class ZeroBase(BasePredictor):
    """Zero mean / uniform class probability baseline (turns ConditionalGP into standalone GP/KRR)."""

    def __init__(self, task: str = "regression", n_classes: int = 2):
        self.task = task
        self.n_classes = int(n_classes)
        self.classes_ = np.arange(self.n_classes)

    def fit(self, X, y: np.ndarray) -> "ZeroBase":
        if self.task != "regression":
            self.n_classes = max(self.n_classes, int(np.max(y)) + 1)
            self.classes_ = np.arange(self.n_classes)
        return self

    def predict(self, X) -> np.ndarray:
        return np.zeros(len(X), dtype=np.float64)

    def predict_proba(self, X) -> np.ndarray:
        return np.full((len(X), self.n_classes), 1.0 / self.n_classes, dtype=np.float64)


class RidgeBase(BasePredictor):
    """Support-only Ridge / LogisticRegression baseline (for E1/E2 controls and fast CPU tests)."""

    def __init__(self, task: str = "regression", seed: int = 42):
        self.task = task
        self.seed = int(seed)
        self._prep = SupportPreprocessor()
        self._model = None
        self.classes_ = np.array([0, 1])

    def fit(self, X, y: np.ndarray) -> "RidgeBase":
        X_p = self._prep.fit_transform(X)
        if self.task == "regression":
            self._model = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(X_p, np.asarray(y, dtype=np.float64))
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._model = LogisticRegression(C=1.0, max_iter=300, random_state=self.seed).fit(X_p, y_int)
        return self

    def predict(self, X) -> np.ndarray:
        assert self._model is not None
        return np.asarray(self._model.predict(self._prep.transform(X)), dtype=np.float64)

    def predict_proba(self, X) -> np.ndarray:
        assert self._model is not None
        return np.asarray(self._model.predict_proba(self._prep.transform(X)), dtype=np.float64)


class LightGBMBase(BasePredictor):
    """Support-only LightGBM baseline (for E1/E2 conventional learner controls)."""

    def __init__(self, task: str = "regression", n_estimators: int = 100, num_leaves: int = 15, seed: int = 42):
        self.task = task
        self.n_estimators = int(n_estimators)
        self.num_leaves = int(num_leaves)
        self.seed = int(seed)
        self._prep = SupportPreprocessor()
        self._model = None
        self.classes_ = np.array([0, 1])

    def fit(self, X, y: np.ndarray) -> "LightGBMBase":
        X_p = self._prep.fit_transform(X)
        params = dict(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        if self.task == "regression":
            self._model = lgb.LGBMRegressor(**params).fit(X_p, np.asarray(y, dtype=np.float64))
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._model = lgb.LGBMClassifier(**params).fit(X_p, y_int)
        return self

    def predict(self, X) -> np.ndarray:
        assert self._model is not None
        return np.asarray(self._model.predict(self._prep.transform(X)), dtype=np.float64)

    def predict_proba(self, X) -> np.ndarray:
        assert self._model is not None
        return np.asarray(self._model.predict_proba(self._prep.transform(X)), dtype=np.float64)


class NativeTabICLBase(BasePredictor):
    """Frozen native TabICLv2 adapter (no LoRA, preserves native TableVectorizer & preprocessing)."""

    def __init__(
        self,
        task: str = "regression",
        *,
        n_estimators: int = 8,
        batch_size: int = 2,
        device: str = "cpu",
        random_state: int = 42,
        allow_auto_download: bool = False,
    ):
        self.task = task
        self.n_estimators = int(n_estimators)
        self.batch_size = int(batch_size)
        self.device = device
        self.random_state = int(random_state)
        self.allow_auto_download = bool(allow_auto_download)
        self._est = None
        self.classes_ = np.array([0, 1])

    @staticmethod
    def _to_df(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.reset_index(drop=True)
        arr = np.asarray(X)
        return pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])

    def fit(self, X, y: np.ndarray) -> "NativeTabICLBase":
        from tabicl import TabICLClassifier, TabICLRegressor

        X_df = self._to_df(X)
        self._X_support_df = X_df
        if self.task == "regression":
            y_arr = np.asarray(y, dtype=np.float64)
            self._est = TabICLRegressor(
                n_estimators=self.n_estimators,
                batch_size=self.batch_size,
                device=self.device,
                allow_auto_download=self.allow_auto_download,
                random_state=self.random_state,
                verbose=False,
            )
            self._est.fit(X_df, y_arr)
            y_sd = float(np.std(y_arr))
            self._y_support_norm = ((y_arr - float(np.mean(y_arr))) / (y_sd if y_sd > 1e-8 else 1.0)).astype(np.float32)
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._est = TabICLClassifier(
                n_estimators=self.n_estimators,
                batch_size=self.batch_size,
                device=self.device,
                allow_auto_download=self.allow_auto_download,
                random_state=self.random_state,
                verbose=False,
            )
            self._est.fit(X_df, y_int)
            self._y_support_norm = y_int.astype(np.float32)
        return self

    def extract_row_embeddings(self, X, max_support_rows: int = 1024, chunk_size: int = 512) -> np.ndarray:
        """Extract query-batch-invariant 512-dim Stage 1+2 row embeddings under fixed support S.

        Uses ``embed_with_test=False`` so column normalization depends solely on S, and
        ``row_interactor`` attends only across columns within each individual row.
        """
        import torch
        from tabicl._model.inference_config import MgrConfig

        assert self._est is not None and hasattr(self, "_X_support_df")
        X_s_enc = np.asarray(self._est.X_encoder_.transform(self._X_support_df), dtype=np.float32)
        y_s = self._y_support_norm
        if len(X_s_enc) > max_support_rows:
            rng = np.random.default_rng(self.random_state)
            keep = rng.choice(len(X_s_enc), size=max_support_rows, replace=False)
            X_s_enc = X_s_enc[keep]
            y_s = y_s[keep]

        X_q_enc = np.asarray(self._est.X_encoder_.transform(self._to_df(X)), dtype=np.float32)
        dev = self._est.device_ if hasattr(self._est, "device_") else torch.device(self.device)
        mc = MgrConfig(use_amp=False, device=dev)
        n_s = len(X_s_enc)

        parts = []
        with torch.no_grad():
            self._est.model_.col_embedder.eval()
            self._est.model_.row_interactor.eval()
            for start in range(0, len(X_q_enc), chunk_size):
                end = min(len(X_q_enc), start + chunk_size)
                X_cat = np.vstack([X_s_enc, X_q_enc[start:end]]).astype(np.float32)
                X_t = torch.from_numpy(X_cat).unsqueeze(0).to(dev)
                y_t = torch.from_numpy(y_s).unsqueeze(0).to(dev)
                emb = self._est.model_.col_embedder(X_t, y_train=y_t, embed_with_test=False, mgr_config=mc)
                R = self._est.model_.row_interactor(emb, mgr_config=mc)
                parts.append(R[0, n_s:].detach().cpu().numpy().astype(np.float64))
        return np.vstack(parts) if parts else np.zeros((0, 512), dtype=np.float64)

    def predict(self, X, chunk_size: int = 2048) -> np.ndarray:
        assert self._est is not None
        df = self._to_df(X)
        if len(df) <= chunk_size:
            return np.asarray(self._est.predict(df), dtype=np.float64)
        parts = [np.asarray(self._est.predict(df.iloc[s : s + chunk_size]), dtype=np.float64) for s in range(0, len(df), chunk_size)]
        return np.concatenate(parts, axis=0)

    def predict_proba(self, X, chunk_size: int = 2048) -> np.ndarray:
        assert self._est is not None
        df = self._to_df(X)
        if len(df) <= chunk_size:
            return np.asarray(self._est.predict_proba(df), dtype=np.float64)
        parts = [np.asarray(self._est.predict_proba(df.iloc[s : s + chunk_size]), dtype=np.float64) for s in range(0, len(df), chunk_size)]
        return np.concatenate(parts, axis=0)
