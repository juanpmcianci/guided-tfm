"""Strictly support-only (train-only) feature preprocessing for kernels and auxiliary learners."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler


class SupportPreprocessor:
    """Fit purely on support set S; transforms S, C, and Q without any C or Q leakage.

    Handles numeric, datetime, boolean, categorical, and high-cardinality/text columns safely
    (numeric median imputation + robust scaling, categorical ordinal encoding with unknown/missing
    sentinels, clipped finite float64 outputs).
    """

    def __init__(self, clip_value: float = 10.0):
        self.clip_value = float(clip_value)
        self._is_df = False
        self._dt_cols: list[str] = []
        self._num_cols: list[str] = []
        self._cat_cols: list[str] = []
        self._ct: ColumnTransformer | None = None
        self._scaler: RobustScaler | None = None
        self._num_medians: np.ndarray | None = None
        self._fitted = False

    def fit(self, X: pd.DataFrame | np.ndarray) -> "SupportPreprocessor":
        if isinstance(X, pd.DataFrame):
            self._is_df = True
            df = X.copy()
            self._dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
            for c in self._dt_cols:
                df[c] = df[c].astype("int64").astype(np.float64) / 1e9

            self._cat_cols = [
                c
                for c in df.columns
                if isinstance(df[c].dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(df[c])
                or pd.api.types.is_string_dtype(df[c])
                or pd.api.types.is_bool_dtype(df[c])
            ]
            self._num_cols = [c for c in df.columns if c not in self._cat_cols]
            for c in self._num_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
            for c in self._cat_cols:
                df[c] = df[c].astype("object").where(df[c].notna(), "__MISSING__").astype(str)

            transformers = []
            if self._num_cols:
                transformers.append(("num", SimpleImputer(strategy="median"), self._num_cols))
            if self._cat_cols:
                transformers.append(
                    (
                        "cat",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            encoded_missing_value=-2,
                        ),
                        self._cat_cols,
                    )
                )
            self._ct = ColumnTransformer(transformers=transformers, remainder="drop")
            X_enc = np.asarray(self._ct.fit_transform(df), dtype=np.float64)
        else:
            self._is_df = False
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            arr = np.where(np.isfinite(arr), arr, np.nan)
            med = np.nanmedian(arr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            self._num_medians = med
            X_enc = np.where(np.isnan(arr), med[None, :], arr)

        X_enc = np.nan_to_num(X_enc, nan=0.0, posinf=0.0, neginf=0.0)
        self._scaler = RobustScaler()
        self._scaler.fit(X_enc)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._fitted or self._scaler is None:
            raise RuntimeError("SupportPreprocessor must be fitted before transform().")

        if self._is_df:
            if not isinstance(X, pd.DataFrame):
                raise TypeError("Expected DataFrame matching fit() input type.")
            df = X.copy()
            for c in self._dt_cols:
                if c in df.columns:
                    df[c] = df[c].astype("int64").astype(np.float64) / 1e9
            for c in self._num_cols:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
            for c in self._cat_cols:
                if c in df.columns:
                    df[c] = df[c].astype("object").where(df[c].notna(), "__MISSING__").astype(str)
            assert self._ct is not None
            X_enc = np.asarray(self._ct.transform(df), dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            arr = np.where(np.isfinite(arr), arr, np.nan)
            assert self._num_medians is not None
            X_enc = np.where(np.isnan(arr), self._num_medians[None, :], arr)

        X_enc = np.nan_to_num(X_enc, nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = self._scaler.transform(X_enc)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(X_scaled, -self.clip_value, self.clip_value).astype(np.float64)

    def fit_transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
