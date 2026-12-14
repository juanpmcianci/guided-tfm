"""Dataset loaders (OpenML + sklearn) and leakage-free fold preprocessing."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import openml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import (
    fetch_california_housing,
    fetch_covtype,
    load_breast_cancer,
    load_diabetes,
    make_friedman1,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder


@dataclass
class DatasetSpec:
    key: str
    name: str
    regime: str
    task: str  # "regression" or "classification"
    source: str  # "sklearn:<id>", "openml:<id>", or "synthetic:<id>"
    max_rows: int = 20000


SUITES: dict[str, list[str]] = {
    "smoke": [
        "diabetes",
        "breast_cancer",
        "friedman_noisy",
        "california_housing",
        "covtype_7c",
    ],
    "pilot": [
        "diabetes",
        "breast_cancer",
        "credit_g",
        "spambase",
        "cpu_act",
        "california_housing",
        "phoneme",
        "covtype_7c",
    ],
    "full": [
        "diabetes",
        "breast_cancer",
        "credit_g",
        "blood_transfusion",
        "friedman_noisy",
        "cpu_act",
        "elevators",
        "california_housing",
        "spambase",
        "phoneme",
        "adult",
        "theorem_proving",
        "covtype_7c",
    ],
}


CATALOG: dict[str, DatasetSpec] = {
    "diabetes": DatasetSpec("diabetes", "Diabetes", "Tiny-N Reg", "regression", "sklearn:diabetes"),
    "breast_cancer": DatasetSpec("breast_cancer", "Breast Cancer", "Tiny-N Clf", "classification", "sklearn:breast_cancer"),
    "credit_g": DatasetSpec("credit_g", "Credit-G (OpenML-31)", "Small-N Clf", "classification", "openml:31"),
    "blood_transfusion": DatasetSpec("blood_transfusion", "Blood Transfusion (OpenML-1464)", "Small-N Clf", "classification", "openml:1464"),
    "friedman_noisy": DatasetSpec("friedman_noisy", "Noisy Friedman+Step", "High-d Reg", "regression", "synthetic:friedman_noisy", max_rows=10400),
    "cpu_act": DatasetSpec("cpu_act", "CPU Activity (OpenML-197)", "Large-N Reg", "regression", "openml:197", max_rows=15000),
    "elevators": DatasetSpec("elevators", "Elevators (OpenML-216)", "Large-N Reg", "regression", "openml:216", max_rows=16599),
    "california_housing": DatasetSpec("california_housing", "California Housing", "Large-N Reg", "regression", "sklearn:california_housing", max_rows=20640),
    "spambase": DatasetSpec("spambase", "Spambase (OpenML-44)", "High-d Binary Clf", "classification", "openml:44", max_rows=10000),
    "phoneme": DatasetSpec("phoneme", "Phoneme (OpenML-1489)", "Medium-N Binary Clf", "classification", "openml:1489", max_rows=10000),
    "adult": DatasetSpec("adult", "Adult (OpenML-1590)", "Large-N Mixed Clf", "classification", "openml:1590", max_rows=20000),
    "theorem_proving": DatasetSpec("theorem_proving", "Theorem Proving (OpenML-1475)", "High-d Multiclass Clf", "classification", "openml:1475", max_rows=10000),
    "covtype_7c": DatasetSpec("covtype_7c", "CoverType 7-Class", "High-d Multiclass Clf", "classification", "sklearn:covtype", max_rows=20000),
}


def load_dataset(spec: DatasetSpec, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Load dataset as (DataFrame X, ndarray y) with optional subsampling to max_rows."""
    rng = np.random.default_rng(seed)

    if spec.source == "sklearn:diabetes":
        d = load_diabetes(as_frame=True)
        X_df, y = d.frame.drop(columns=[d.target.name]), d.target.to_numpy(dtype=np.float64)
    elif spec.source == "sklearn:breast_cancer":
        d = load_breast_cancer(as_frame=True)
        X_df, y = d.data, d.target.to_numpy(dtype=int)
    elif spec.source == "sklearn:california_housing":
        d = fetch_california_housing(as_frame=True)
        X_df, y = d.data, d.target.to_numpy(dtype=np.float64)
    elif spec.source == "sklearn:covtype":
        d = fetch_covtype(as_frame=True)
        X_df = d.data
        y = (d.target.to_numpy(dtype=int) - 1)
    elif spec.source == "synthetic:friedman_noisy":
        X_sig, y_sig = make_friedman1(n_samples=spec.max_rows, n_features=10, noise=0.5, random_state=seed)
        y_sig = y_sig + 4.0 * (X_sig[:, 0] > 0.5) * (X_sig[:, 1] < 0.6)
        X_all = np.hstack([X_sig, rng.normal(0, 1, size=(spec.max_rows, 50))])
        cols = [f"f{i}" for i in range(X_all.shape[1])]
        X_df, y = pd.DataFrame(X_all, columns=cols), y_sig.astype(np.float64)
    elif spec.source.startswith("openml:"):
        did = int(spec.source.split(":")[1])
        ds = openml.datasets.get_dataset(did, download_data=True)
        X_df, y_ser, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
        valid = ~pd.isna(y_ser)
        X_df = X_df.loc[valid].reset_index(drop=True)
        y_ser = y_ser.loc[valid].reset_index(drop=True)
        if spec.task == "classification":
            y = LabelEncoder().fit_transform(y_ser.astype(str)).astype(int)
        else:
            y = y_ser.to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"Unknown dataset source: {spec.source}")

    if len(X_df) > spec.max_rows:
        idx = rng.choice(len(X_df), size=spec.max_rows, replace=False)
        X_df = X_df.iloc[idx].reset_index(drop=True)
        y = y[idx]

    return X_df, y


def preprocess_fold(X_train_df: pd.DataFrame, X_test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Leakage-free fold preprocessing: ordinal-encode categoricals and median-impute numerics."""
    cat_cols = [
        c for c in X_train_df.columns
        if isinstance(X_train_df[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(X_train_df[c])
        or pd.api.types.is_string_dtype(X_train_df[c])
        or pd.api.types.is_bool_dtype(X_train_df[c])
    ]
    num_cols = [c for c in X_train_df.columns if c not in cat_cols]

    transformers = []
    if num_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median"), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)),
                ]),
                cat_cols,
            )
        )

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    X_tr = ct.fit_transform(X_train_df).astype(np.float32)
    X_te = ct.transform(X_test_df).astype(np.float32)
    return X_tr, X_te
