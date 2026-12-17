"""Controlled synthetic DGP suite with known ground-truth f*(x) / p*(x) (Section 4, E1b)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import expit, softmax


@dataclass
class SyntheticTask:
    name: str
    task: str  # "regression", "binary", "multiclass"
    X_train: np.ndarray
    y_train: np.ndarray
    f_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    f_test: np.ndarray  # true f*(x) for regression or true class probs p*(x) for classification
    n_classes: int = 1


def make_synthetic_dgp(
    dgp_name: str,
    *,
    n_train: int = 512,
    n_test: int = 1024,
    d: int = 10,
    noise_std: float = 0.25,
    seed: int = 42,
) -> SyntheticTask:
    """Generate a deterministic synthetic DGP from the E1b table."""
    rng = np.random.default_rng(seed)
    X_all = rng.standard_normal(size=(n_train + n_test, d))

    if dgp_name == "linear_plus_smooth":
        w = rng.standard_normal(d) / np.sqrt(d)
        f_lin = X_all @ w
        f_nl = 1.5 * np.sin(1.2 * X_all[:, 0]) + 1.0 * np.cos(X_all[:, 1] * X_all[:, 2])
        f_all = f_lin + f_nl
        y_all = f_all + rng.normal(0.0, noise_std, size=len(X_all))
        task, n_classes = "regression", 1

    elif dgp_name == "sparse_interactions":
        f_all = (
            1.8 * X_all[:, 0] * X_all[:, 1]
            - 1.2 * np.maximum(0.0, X_all[:, 2]) * X_all[:, 3]
            + 0.8 * (X_all[:, 0] ** 2 - 1.0)
        )
        y_all = f_all + rng.normal(0.0, noise_std, size=len(X_all))
        task, n_classes = "regression", 1

    elif dgp_name == "piecewise_tree":
        f_all = (
            2.0 * ((X_all[:, 0] > 0.3) & (X_all[:, 1] < 0.5)).astype(np.float64)
            - 1.5 * (X_all[:, 2] > 0.0).astype(np.float64)
            + 1.2 * ((X_all[:, 3] > -0.5) & (X_all[:, 4] > 0.2)).astype(np.float64)
        )
        y_all = f_all + rng.normal(0.0, noise_std, size=len(X_all))
        task, n_classes = "regression", 1

    elif dgp_name == "pure_noise":
        # Pure linear DGP where a linear base is correctly specified (tests abstention / no negative transfer)
        w = rng.standard_normal(d) / np.sqrt(d)
        f_all = X_all @ w
        y_all = f_all + rng.normal(0.0, noise_std, size=len(X_all))
        task, n_classes = "regression", 1

    elif dgp_name == "heteroskedastic":
        f_all = np.sin(1.5 * X_all[:, 0]) + 0.8 * X_all[:, 1]
        sigma = noise_std * (0.5 + 1.5 * expit(2.0 * X_all[:, 2]))
        y_all = f_all + rng.normal(0.0, sigma)
        task, n_classes = "regression", 1

    elif dgp_name == "binary_logit_nonlinear":
        logits = (
            1.2 * X_all[:, 0]
            - 0.8 * X_all[:, 1]
            + 1.6 * np.sin(1.3 * X_all[:, 2])
            + 1.4 * (X_all[:, 0] * X_all[:, 1])
        )
        p1 = expit(logits)
        f_all = np.stack([1.0 - p1, p1], axis=1)
        y_all = (rng.uniform(size=len(X_all)) < p1).astype(int)
        task, n_classes = "binary", 2

    elif dgp_name == "multiclass_logit_nonlinear":
        c0 = 1.2 * X_all[:, 0] + 1.5 * np.sin(X_all[:, 1])
        c1 = -1.0 * X_all[:, 0] + 1.4 * (X_all[:, 1] * X_all[:, 2])
        c2 = 1.3 * ((X_all[:, 2] > 0.0).astype(np.float64) - 0.5) * 2.0 - 0.8 * X_all[:, 3]
        logits = np.stack([c0, c1, c2], axis=1)
        f_all = softmax(logits, axis=1)
        cdf = np.cumsum(f_all, axis=1)
        u = rng.uniform(size=(len(X_all), 1))
        y_all = np.argmax(u < cdf, axis=1).astype(int)
        task, n_classes = "multiclass", 3

    else:
        raise ValueError(f"Unknown synthetic DGP: {dgp_name}")

    return SyntheticTask(
        name=dgp_name,
        task=task,
        X_train=X_all[:n_train],
        y_train=y_all[:n_train],
        f_train=f_all[:n_train],
        X_test=X_all[n_train:],
        y_test=y_all[n_train:],
        f_test=f_all[n_train:],
        n_classes=n_classes,
    )
