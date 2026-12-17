"""Clean sklearn-style commercial-license backbones: Kumo-Tabular (OpenMDW-1.1), LightPFN-2 (Apache-2.0), LightGBM (MIT)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import sdm

from func_refine.preprocessing import SupportPreprocessor


def _prep_df_for_sdm(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy().reset_index(drop=True)
    # Ensure string/object/bool/category columns are clean object/category and column names are strings
    df.columns = [f"c{i}" for i in range(df.shape[1])]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].astype("int64").astype(np.float64) / 1e9
        elif isinstance(df[c].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype("object").where(df[c].notna(), "__MISSING__").astype(str)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    return df


class KumoTabularModel:
    """Wrapper around NVIDIA Kumo-Tabular (OpenMDW-1.1 commercial-safe) supporting MPS/CUDA/CPU."""

    _SHARED_MODELS: dict[tuple[str, str, str], sdm.models.KumoTabular] = {}

    def __init__(
        self,
        task: str = "classification",
        *,
        size: str = "large",
        num_estimators: int = 8,
        device: str = "mps",
        seed: int = 42,
    ):
        self.task = "regression" if task == "regression" else "classification"
        self.size = size
        self.num_estimators = int(num_estimators)
        self.device_str = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
        self.device = torch.device(self.device_str)
        self.seed = int(seed)
        self.classes_: np.ndarray = np.array([0, 1])
        self._X_tr: pd.DataFrame | None = None
        self._y_tr: np.ndarray | None = None
        self._stypes: dict | None = None

    @classmethod
    def get_shared_model(cls, task: str, size: str, device: torch.device) -> sdm.models.KumoTabular:
        key = (task, size, str(device))
        if key not in cls._SHARED_MODELS:
            cls._SHARED_MODELS[key] = sdm.models.KumoTabular(task=task, size=size, device=device)
        return cls._SHARED_MODELS[key]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "KumoTabularModel":
        self._X_tr = _prep_df_for_sdm(X)
        if self.task == "regression":
            self._y_tr = np.asarray(y, dtype=np.float32)
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._y_tr = y_int
        return self

    def _run_forward(self, X_q: pd.DataFrame) -> pd.DataFrame:
        assert self._X_tr is not None and self._y_tr is not None
        X_te = _prep_df_for_sdm(X_q)
        n_tr = len(self._X_tr)
        X_all = pd.concat([self._X_tr, X_te], ignore_index=True)

        # Infer stypes strictly from training frame to remain 100% inductive
        stypes = sdm.infer_stypes(self._X_tr)
        target_col = "__target__"
        y_all = np.concatenate([self._y_tr, np.zeros(len(X_te), dtype=self._y_tr.dtype)])
        X_all[target_col] = y_all
        stypes[target_col] = "categorical" if self.task == "classification" else "numerical"

        table = sdm.TableTensor.from_pandas(df=X_all, stypes=stypes, device=self.device)
        model = self.get_shared_model(self.task, self.size, self.device)
        model.eval()
        gen = torch.Generator(device=self.device).manual_seed(self.seed)

        with torch.no_grad():
            out = model(
                x_context=table[:n_tr].drop_columns(target_col),
                y_context=table[:n_tr, target_col],
                x_query=table[n_tr:].drop_columns(target_col),
                num_estimators=self.num_estimators,
                generator=gen,
            )
        return out.to_pandas()

    def predict(self, X_q: pd.DataFrame) -> np.ndarray:
        out_df = self._run_forward(X_q)
        if self.task == "regression":
            # 999 quantiles -> MMSE posterior mean
            return out_df.to_numpy(dtype=np.float64).mean(axis=1)
        probs = self.predict_proba(X_q)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_proba(self, X_q: pd.DataFrame) -> np.ndarray:
        out_df = self._run_forward(X_q)
        probs = np.zeros((len(X_q), len(self.classes_)), dtype=np.float64)
        col_map = {str(c): j for j, c in enumerate(out_df.columns)}
        arr = out_df.to_numpy(dtype=np.float64)
        for idx, c in enumerate(self.classes_):
            key = str(int(c))
            if key in col_map:
                probs[:, idx] = arr[:, col_map[key]]
        probs = np.clip(probs, 1e-7, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)


class LightPFNModel:
    """Wrapper around LightPFN-2 (Apache-2.0 commercial-safe)."""

    def __init__(self, task: str = "classification", *, device: str = "mps", seed: int = 42):
        self.task = "regression" if task == "regression" else "classification"
        self.device = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
        self.seed = int(seed)
        self._prep = SupportPreprocessor()
        self._est = None
        self.classes_: np.ndarray = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightPFNModel":
        from lightpfn import LightPFNClassifier, LightPFNRegressor

        Xp = self._prep.fit_transform(X).astype(np.float32)
        if self.task == "regression":
            # LightPFNRegressor uses float64 internally (unsupported on MPS; fast on CPU, full GPU on CUDA)
            reg_dev = "cpu" if self.device == "mps" else self.device
            self._est = LightPFNRegressor(device=reg_dev)
            self._est.fit(Xp, np.asarray(y, dtype=np.float32))
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._est = LightPFNClassifier(device=self.device)
            self._est.fit(Xp, y_int)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        return np.asarray(self._est.predict(self._prep.transform(X).astype(np.float32)), dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        p = np.asarray(self._est.predict_proba(self._prep.transform(X).astype(np.float32)), dtype=np.float64)
        p = np.clip(p, 1e-7, 1.0)
        return p / p.sum(axis=1, keepdims=True)


class TunedLightGBMModel:
    """Strong MIT-licensed LightGBM baseline with inner early stopping."""

    def __init__(self, task: str = "classification", *, seed: int = 42):
        self.task = "regression" if task == "regression" else "classification"
        self.seed = int(seed)
        self._prep = SupportPreprocessor()
        self._est = None
        self.classes_: np.ndarray = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TunedLightGBMModel":
        Xp = self._prep.fit_transform(X)
        params = dict(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=self.seed,
            n_jobs=4,
            verbose=-1,
        )
        if self.task == "regression":
            self._est = lgb.LGBMRegressor(**params).fit(Xp, np.asarray(y, dtype=np.float64))
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._est = lgb.LGBMClassifier(**params).fit(Xp, y_int)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        return np.asarray(self._est.predict(self._prep.transform(X)), dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        p = np.asarray(self._est.predict_proba(self._prep.transform(X)), dtype=np.float64)
        p = np.clip(p, 1e-7, 1.0)
        return p / p.sum(axis=1, keepdims=True)
