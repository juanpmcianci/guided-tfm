"""100% inductive tabular featurizer for Impulse-T1 v2.

Handles the four BeyondArena failure modes cleanly without any test-set leakage:
1. Free-text columns: TF-IDF (word + char n-grams) -> TruncatedSVD + basic text stats, fit strictly on X_train.
2. Datetime columns: rich calendar + epoch numerical expansion (also records the primary time column for temporal recency sampling).
3. Wide tables (D > max_kumo_cols): fast supervised univariate top-K feature selector fit strictly on (X_train, y_train) so Kumo-Tabular keeps the most informative 500 columns instead of dropping 97% at random.
4. Clean numeric/categorical formatting for Kumo-Tabular (sdm), LightGBM, and CatBoost.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import f_classif, f_regression

warnings.filterwarnings("ignore")

_SHARED_ST_MODEL: dict[str, Any] = {}


def _get_sentence_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Lazy-load Apache-2.0 SentenceTransformer on CUDA when available (None if unavailable)."""
    if model_name in _SHARED_ST_MODEL:
        return _SHARED_ST_MODEL[model_name]
    try:
        import torch
        if not torch.cuda.is_available():
            _SHARED_ST_MODEL[model_name] = None
            return None
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(model_name, device="cuda")
        _SHARED_ST_MODEL[model_name] = m
        return m
    except Exception:
        _SHARED_ST_MODEL[model_name] = None
        return None


def _is_text_series(s: pd.Series) -> bool:
    """Detect free-text string columns (high cardinality + multi-word or long strings)."""
    if not (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
    ):
        return False
    non_null = s.dropna().astype(str)
    if len(non_null) < 50:
        return False
    sample = non_null.iloc[: min(len(non_null), 5000)]
    n_uniq = sample.nunique()
    if n_uniq < 30:
        return False
    uniq_ratio = n_uniq / max(1, len(sample))
    avg_words = sample.str.split().str.len().mean()
    avg_len = sample.str.len().mean()
    return (avg_words >= 2.5 and uniq_ratio >= 0.03) or (avg_len >= 35.0 and uniq_ratio >= 0.05)


def _try_parse_datetime(s: pd.Series) -> pd.Series | None:
    """Return parsed datetime64 series if column is datetime or ISO-date strings."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return None
    non_null = s.dropna().astype(str)
    if len(non_null) < 20:
        return None
    sample = non_null.iloc[: min(len(non_null), 200)]
    # Quick heuristic: must contain '-' or '/' and digits, and average length 8..30
    avg_len = sample.str.len().mean()
    if not (7.0 <= avg_len <= 35.0):
        return None
    if not sample.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", regex=True).mean() > 0.7:
        return None
    try:
        parsed = pd.to_datetime(s, errors="coerce", utc=True)
        if parsed.notna().mean() > 0.7:
            return parsed.dt.tz_localize(None)
    except Exception:
        pass
    return None


class ImpulseFeaturizer:
    """Inductive featurizer producing clean frames for both Kumo-Tabular and GBDTs."""

    def __init__(
        self,
        *,
        task: str = "classification",
        svd_components_per_col: int = 16,
        max_total_text_svd: int = 64,
        max_tfidf_features: int = 10000,
        max_kumo_cols: int = 480,
        seed: int = 42,
    ):
        self.task = "regression" if task == "regression" else "classification"
        self.svd_components_per_col = int(svd_components_per_col)
        self.max_total_text_svd = int(max_total_text_svd)
        self.max_tfidf_features = int(max_tfidf_features)
        self.max_kumo_cols = int(max_kumo_cols)
        self.seed = int(seed)

        self._orig_cols: list[Any] = []
        self._dt_cols: list[Any] = []
        self._text_cols: list[Any] = []
        self._cat_cols: list[Any] = []
        self._num_cols: list[Any] = []
        self._text_pipes: dict[Any, tuple[TfidfVectorizer, TruncatedSVD]] = {}
        self._dense_text_pca: dict[Any, PCA] = {}
        self._kumo_selected_cols: list[str] | None = None
        self.primary_time_col_: str | None = None
        self.cat_feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ImpulseFeaturizer":
        df = X.reset_index(drop=True)
        self._orig_cols = list(df.columns)
        self._dt_cols = []
        self._text_cols = []
        self._cat_cols = []
        self._num_cols = []
        self._text_pipes = {}

        # 1. Classify columns strictly on X_train
        for col in self._orig_cols:
            s = df[col]
            dt = _try_parse_datetime(s)
            if dt is not None:
                self._dt_cols.append(col)
            elif _is_text_series(s):
                self._text_cols.append(col)
            elif (
                isinstance(s.dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(s)
                or pd.api.types.is_string_dtype(s)
                or pd.api.types.is_bool_dtype(s)
            ):
                self._cat_cols.append(col)
            else:
                self._num_cols.append(col)

        # 2. Fit TF-IDF + TruncatedSVD (and GPU dense MiniLM + PCA on CUDA) per text column strictly on X_train
        self._dense_text_pca = {}
        if self._text_cols:
            n_comp = max(4, min(self.svd_components_per_col, self.max_total_text_svd // max(1, len(self._text_cols))))
            fit_n = min(len(df), 100_000)
            st_model = _get_sentence_embedder()
            for col in self._text_cols:
                txt = df[col].iloc[:fit_n].astype("object").fillna("").astype(str)
                # 2a. Dense Apache-2.0 MiniLM embeddings on CUDA (deduplicated for speed) -> PCA fit on X_train
                if st_model is not None:
                    try:
                        uniq_vals = txt.unique().tolist()
                        if len(uniq_vals) >= 4:
                            emb_u = st_model.encode(
                                uniq_vals[:50_000], batch_size=256, show_progress_bar=False, normalize_embeddings=True
                            )
                            k_pca = min(n_comp, emb_u.shape[0] - 1, emb_u.shape[1])
                            if k_pca >= 2:
                                pca = PCA(n_components=k_pca, random_state=self.seed)
                                pca.fit(emb_u)
                                self._dense_text_pca[col] = pca
                    except Exception:
                        pass
                # 2b. Always also fit TF-IDF + TruncatedSVD (captures exact n-gram / ID tokens)
                try:
                    vec = TfidfVectorizer(
                        max_features=self.max_tfidf_features,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=2,
                        token_pattern=r"(?u)\b\w+\b",
                    )
                    mat = vec.fit_transform(txt)
                    k = min(n_comp, max(1, mat.shape[1] - 1))
                    if k >= 1 and mat.shape[1] >= 2:
                        svd = TruncatedSVD(n_components=k, random_state=self.seed)
                        svd.fit(mat)
                        self._text_pipes[col] = (vec, svd)
                except Exception:
                    continue

        self._hour_cols = {col for col in self._dt_cols
                           if pd.to_datetime(df[col], errors="coerce", utc=True).dt.hour.nunique() > 1}
        # 3. Transform X_train to record feature schema & fit wide-D selector if needed
        X_tr_fe = self._transform_base(df)
        self.cat_feature_names_ = [
            c for c in X_tr_fe.columns if isinstance(X_tr_fe[c].dtype, pd.CategoricalDtype)
        ]

        # Identify primary time column (epoch_days) for temporal recency ordering
        dt_epoch_cols = [c for c in X_tr_fe.columns if c.endswith("__dt_epoch")]
        if dt_epoch_cols:
            self.primary_time_col_ = dt_epoch_cols[0]
        else:
            # Also check if any original column name suggests timestamp/year/date
            for col_i, orig in enumerate(self._orig_cols):
                name_l = str(orig).lower()
                if any(tok in name_l for tok in ("timestamp", "datetime", "date", "year", "time")) and orig in self._num_cols:
                    cname = f"num_{col_i}"
                    if cname in X_tr_fe.columns:
                        self.primary_time_col_ = cname
                        break

        # 4. Supervised top-K feature selection for Kumo if D > max_kumo_cols
        if X_tr_fe.shape[1] > self.max_kumo_cols:
            self._kumo_selected_cols = self._select_top_k_cols(X_tr_fe, y, self.max_kumo_cols)
        else:
            self._kumo_selected_cols = None

        return self

    def _select_top_k_cols(self, X_fe: pd.DataFrame, y: np.ndarray, k: int) -> list[str]:
        """Fast supervised univariate F-test on a <=25k subsample to select top-K informative columns."""
        n = len(X_fe)
        if n > 25_000:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(n, size=25_000, replace=False)
            X_sub = X_fe.iloc[idx]
            y_sub = y[idx]
        else:
            X_sub = X_fe
            y_sub = y

        mat = np.empty((len(X_sub), X_sub.shape[1]), dtype=np.float32)
        for j, c in enumerate(X_sub.columns):
            if isinstance(X_sub[c].dtype, pd.CategoricalDtype):
                vals = X_sub[c].cat.codes.to_numpy(dtype=np.float32)
            else:
                vals = X_sub[c].to_numpy(dtype=np.float32)
            med = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
            mat[:, j] = np.where(np.isfinite(vals), vals, med)

        try:
            if self.task == "regression":
                scores, _ = f_regression(mat, np.asarray(y_sub, dtype=np.float64))
            else:
                scores, _ = f_classif(mat, np.asarray(y_sub, dtype=int))
            scores = np.where(np.isfinite(scores), scores, -1.0)
        except Exception:
            scores = np.nanvar(mat, axis=0)

        top_idx = np.argsort(scores)[::-1][:k]
        top_idx = np.sort(top_idx)
        return [X_fe.columns[i] for i in top_idx]

    def _transform_base(self, df: pd.DataFrame) -> pd.DataFrame:
        out_dict: dict[str, Any] = {}

        for idx, col in enumerate(self._orig_cols):
            if col not in df.columns:
                continue
            s = df[col]

            if col in self._num_cols:
                out_dict[f"num_{idx}"] = pd.to_numeric(s, errors="coerce").astype(np.float32)

            elif col in self._cat_cols:
                vals = s.astype("object").where(s.notna(), "__MISSING__").astype(str)
                out_dict[f"cat_{idx}"] = vals.astype("category")

            elif col in self._dt_cols:
                dt = pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)
                epoch = (dt.astype("int64") // 10**9).astype(np.float64) / 86400.0
                epoch = epoch.where(dt.notna(), np.nan)
                out_dict[f"dt_{idx}__dt_epoch"] = epoch.astype(np.float32)
                out_dict[f"dt_{idx}_year"] = dt.dt.year.astype(np.float32)
                out_dict[f"dt_{idx}_month"] = dt.dt.month.astype(np.float32)
                out_dict[f"dt_{idx}_day"] = dt.dt.day.astype(np.float32)
                out_dict[f"dt_{idx}_dow"] = dt.dt.dayofweek.astype(np.float32)
                out_dict[f"dt_{idx}_doy"] = dt.dt.dayofyear.astype(np.float32)
                if col in self._hour_cols:
                    out_dict[f"dt_{idx}_hour"] = dt.dt.hour.astype(np.float32)

            elif col in self._text_cols:
                txt = s.astype("object").fillna("").astype(str)
                out_dict[f"txt_{idx}_len"] = txt.str.len().astype(np.float32)
                out_dict[f"txt_{idx}_words"] = txt.str.split().str.len().astype(np.float32)
                out_dict[f"txt_{idx}_digits"] = txt.str.count(r"\d").astype(np.float32)
                out_dict[f"txt_{idx}_upper"] = txt.str.count(r"[A-Z]").astype(np.float32)
                if col in self._dense_text_pca:
                    st_model = _get_sentence_embedder()
                    if st_model is not None:
                        try:
                            codes, uniques = pd.factorize(txt, sort=False)
                            emb_u = st_model.encode(
                                list(uniques), batch_size=256, show_progress_bar=False, normalize_embeddings=True
                            )
                            red_u = self._dense_text_pca[col].transform(emb_u).astype(np.float32)
                            red = red_u[codes]
                            for j in range(red.shape[1]):
                                out_dict[f"txt_{idx}_emb{j}"] = red[:, j]
                        except Exception:
                            pass
                if col in self._text_pipes:
                    vec, svd = self._text_pipes[col]
                    emb = svd.transform(vec.transform(txt)).astype(np.float32)
                    for j in range(emb.shape[1]):
                        out_dict[f"txt_{idx}_svd{j}"] = emb[:, j]

        return pd.DataFrame(out_dict, index=np.arange(len(df)))

    def transform_full(self, X: pd.DataFrame) -> pd.DataFrame:
        """Full featurized DataFrame for LightGBM / CatBoost."""
        return self._transform_base(X.reset_index(drop=True))

    def transform_for_kumo(self, X_fe: pd.DataFrame) -> pd.DataFrame:
        """Subset to top-K informative columns for Kumo-Tabular when D > max_kumo_cols."""
        if self._kumo_selected_cols is not None:
            return X_fe[self._kumo_selected_cols].copy()
        return X_fe

    def get_time_values(self, X_fe: pd.DataFrame) -> np.ndarray | None:
        if self.primary_time_col_ and self.primary_time_col_ in X_fe.columns:
            vals = X_fe[self.primary_time_col_].to_numpy(dtype=np.float64)
            if np.isfinite(vals).mean() > 0.5 and np.nanstd(vals) > 0:
                return vals
        return None
