"""Offset-logit MAP & Laplace classification refinement + Temperature Scaling baseline (Section 2.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax

from func_refine.base import BasePredictor
from func_refine.kernels import KernelComponent, KernelMixture, build_default_kernels
from func_refine.preprocessing import SupportPreprocessor
from func_refine.regression import _cholesky_with_jitter
from func_refine.splits import SupportCalibrationSplit, make_sc_splits


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities to identifiable logits: binary scalar logit or multiclass sum-zero log-probs."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    p = p / p.sum(axis=1, keepdims=True)
    if p.shape[1] == 2:
        return np.log(p[:, 1] / p[:, 0])
    log_p = np.log(p)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def _logits_to_probs(logits: np.ndarray, n_classes: int) -> np.ndarray:
    if n_classes == 2:
        p1 = expit(logits)
        p = np.stack([1.0 - p1, p1], axis=1)
    else:
        p = softmax(logits, axis=1)
    p = np.clip(p, 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


@dataclass
class ClassificationDiagnostics:
    n_classes: int
    reg_strength: float
    converged: bool
    used_fallback: bool
    train_nll_base: float
    train_nll_refined: float
    temperature: float | None = None


class TemperatureScalingClassifier:
    """Mandatory baseline: scalar temperature scaling of frozen base logits on C."""

    def __init__(self, base_model: BasePredictor, eps: float = 1e-6):
        self.base_model = base_model
        self.eps = float(eps)
        self.n_classes_: int = 2
        self.temperature_: float = 1.0
        self.diagnostics_: ClassificationDiagnostics | None = None

    def fit_support(self, X_S, y_S: np.ndarray, *, n_classes: int | None = None) -> "TemperatureScalingClassifier":
        y_arr = np.asarray(y_S, dtype=int)
        self.n_classes_ = int(n_classes) if n_classes is not None else int(np.max(y_arr) + 1)
        self.base_model.fit(X_S, y_arr)
        return self

    def condition(self, X_C, y_C: np.ndarray) -> "TemperatureScalingClassifier":
        y_arr = np.asarray(y_C, dtype=int)
        p_C = self._base_proba(X_C)
        g_C = _probs_to_logits(p_C, eps=self.eps)

        def nll_of_log_t(log_t: np.ndarray) -> float:
            t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
            scaled = g_C / t
            if self.n_classes_ == 2:
                # binary NLL = mean(log(1+exp(g)) - y*g)
                loss = np.mean(np.logaddexp(0.0, scaled) - y_arr * scaled)
            else:
                lsm = log_softmax(scaled, axis=1)
                loss = -np.mean(lsm[np.arange(len(y_arr)), y_arr])
            return float(loss)

        base_nll = nll_of_log_t(np.array([0.0]))
        res = minimize(nll_of_log_t, np.array([0.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0)])
        self.temperature_ = float(np.exp(res.x[0])) if res.success and np.isfinite(res.fun) else 1.0
        self.diagnostics_ = ClassificationDiagnostics(
            n_classes=self.n_classes_,
            reg_strength=0.0,
            converged=bool(res.success),
            used_fallback=not bool(res.success),
            train_nll_base=base_nll,
            train_nll_refined=float(res.fun) if np.isfinite(res.fun) else base_nll,
            temperature=self.temperature_,
        )
        return self

    def _base_proba(self, X) -> np.ndarray:
        p = np.asarray(self.base_model.predict_proba(X), dtype=np.float64)
        if p.shape[1] < self.n_classes_:
            full = np.full((len(p), self.n_classes_), self.eps, dtype=np.float64)
            classes = getattr(self.base_model, "classes_", np.arange(p.shape[1]))
            for j, c in enumerate(classes):
                if 0 <= int(c) < self.n_classes_:
                    full[:, int(c)] = p[:, j]
            p = full
        p = np.clip(p, self.eps, 1.0)
        return p / p.sum(axis=1, keepdims=True)

    def predict_proba(self, X_Q) -> np.ndarray:
        p_Q = self._base_proba(X_Q)
        g_Q = _probs_to_logits(p_Q, eps=self.eps)
        return _logits_to_probs(g_Q / self.temperature_, self.n_classes_)


class OffsetLogitClassifier:
    """Strict S-conditioned offset-logit RKHS/GP classification refinement (Section 2.2).

    Models g(x) = g_S(x) + h(x) with h ~ GP(0, k_S), fitting MAP by minimizing
        sum_i CE(y_i, g_S(x_i) + h(x_i)) + 0.5 * reg_strength * ||h||_{H_k}^2
    in dual representer coordinates h = K alpha (convex for fixed kernel).
    Supports both MAP plug-in and Laplace posterior predictive (averaging probabilities
    over Gaussian draws of logits).
    """

    def __init__(
        self,
        base_model: BasePredictor,
        kernel_components: Sequence[KernelComponent] | None = None,
        *,
        kernel_keys: Sequence[str] = ("K0", "K1", "K3"),
        mode: Literal["map", "laplace", "zero"] = "map",
        reg_strength: float = 1.0,
        correction_strength: float = 1.0,
        laplace_draws: int = 64,
        eps: float = 1e-6,
        seed: int = 42,
    ):
        self.base_model = base_model
        self.kernel_components = list(kernel_components) if kernel_components is not None else None
        self.kernel_keys = tuple(kernel_keys)
        self.mode = mode
        self.reg_strength = float(reg_strength)
        self.correction_strength = float(correction_strength)
        self.laplace_draws = int(laplace_draws)
        self.eps = float(eps)
        self.seed = int(seed)

        self.n_classes_: int = 2
        self.preprocessor: SupportPreprocessor | None = None
        self.kernel: KernelMixture | None = None
        self._X_C_proc: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._laplace_cho: tuple[np.ndarray, bool] | None = None
        self._W_diag: np.ndarray | None = None
        self.diagnostics_: ClassificationDiagnostics | None = None

    def _base_proba(self, X) -> np.ndarray:
        p = np.asarray(self.base_model.predict_proba(X), dtype=np.float64)
        if p.shape[1] != self.n_classes_:
            full = np.full((len(p), self.n_classes_), self.eps, dtype=np.float64)
            classes = getattr(self.base_model, "classes_", np.arange(p.shape[1]))
            for j, c in enumerate(classes):
                if 0 <= int(c) < self.n_classes_:
                    full[:, int(c)] = p[:, j]
            p = full
        p = np.clip(p, self.eps, 1.0)
        return p / p.sum(axis=1, keepdims=True)

    def fit_support(self, X_S, y_S: np.ndarray, *, n_classes: int | None = None) -> "OffsetLogitClassifier":
        y_arr = np.asarray(y_S, dtype=int)
        self.n_classes_ = int(n_classes) if n_classes is not None else int(np.max(y_arr) + 1)
        self.base_model.fit(X_S, y_arr)
        self.preprocessor = SupportPreprocessor()
        X_S_proc = self.preprocessor.fit_transform(X_S)

        if self.mode == "zero":
            return self

        comps = (
            self.kernel_components
            if self.kernel_components is not None
            else build_default_kernels(task="classification", include=self.kernel_keys, seed=self.seed)
        )
        self.kernel = KernelMixture(comps)
        self.kernel.fit(X_S_proc, y_arr)
        return self

    def condition(self, X_C, y_C: np.ndarray) -> "OffsetLogitClassifier":
        y_arr = np.asarray(y_C, dtype=int)
        n_C = len(y_arr)
        p_C = self._base_proba(X_C)
        g_S = _probs_to_logits(p_C, eps=self.eps)

        if self.n_classes_ == 2:
            base_nll = float(np.mean(np.logaddexp(0.0, g_S) - y_arr * g_S))
        else:
            lsm = log_softmax(g_S, axis=1)
            base_nll = float(-np.mean(lsm[np.arange(n_C), y_arr]))

        if self.mode == "zero" or self.correction_strength == 0.0 or n_C == 0:
            self._alpha = None
            self.diagnostics_ = ClassificationDiagnostics(
                n_classes=self.n_classes_,
                reg_strength=self.reg_strength,
                converged=True,
                used_fallback=False,
                train_nll_base=base_nll,
                train_nll_refined=base_nll,
            )
            return self

        assert self.preprocessor is not None and self.kernel is not None
        X_C_proc = self.preprocessor.transform(X_C)
        self._X_C_proc = X_C_proc
        K_CC = self.kernel(X_C_proc)
        # Mild diagonal jitter for numerical convexity in dual coordinates
        K_reg = K_CC.copy()
        K_reg[np.diag_indices(n_C)] += 1e-6

        lam = max(self.reg_strength, 1e-6)

        try:
            if self.n_classes_ == 2:
                def obj_and_grad(a: np.ndarray) -> tuple[float, np.ndarray]:
                    h = K_reg @ a
                    g = g_S + h
                    p = expit(g)
                    loss = float(np.sum(np.logaddexp(0.0, g) - y_arr * g) + 0.5 * lam * (a @ h))
                    grad = K_reg @ ((p - y_arr) + lam * a)
                    return loss, grad

                res = minimize(
                    obj_and_grad,
                    np.zeros(n_C, dtype=np.float64),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 100},
                )
                alpha = res.x
                if not np.isfinite(alpha).all():
                    raise RuntimeError("Non-finite binary MAP alpha.")
                self._alpha = alpha
                g_map = g_S + K_reg @ alpha
                ref_nll = float(np.mean(np.logaddexp(0.0, g_map) - y_arr * g_map))

                if self.mode == "laplace":
                    p_map = expit(g_map)
                    w = np.maximum(p_map * (1.0 - p_map), 1e-8)
                    self._W_diag = w
                    # B = I + (1/lam) W^{1/2} K W^{1/2}
                    sw = np.sqrt(w)
                    B = np.eye(n_C) + (1.0 / lam) * ((sw[:, None] * K_CC) * sw[None, :])
                    self._laplace_cho, _ = _cholesky_with_jitter(B)
            else:
                C = self.n_classes_
                Y_oh = np.zeros((n_C, C), dtype=np.float64)
                Y_oh[np.arange(n_C), y_arr] = 1.0

                def obj_and_grad_mc(a_flat: np.ndarray) -> tuple[float, np.ndarray]:
                    A = a_flat.reshape(n_C, C)
                    # Enforce sum-zero across classes for identifiability
                    A = A - np.mean(A, axis=1, keepdims=True)
                    H = K_reg @ A
                    G = g_S + H
                    lsm = log_softmax(G, axis=1)
                    P = np.exp(lsm)
                    nll = -float(np.sum(Y_oh * lsm))
                    pen = 0.5 * lam * float(np.sum(A * H))
                    grad_A = K_reg @ ((P - Y_oh) + lam * A)
                    grad_A = grad_A - np.mean(grad_A, axis=1, keepdims=True)
                    return nll + pen, grad_A.ravel()

                res = minimize(
                    obj_and_grad_mc,
                    np.zeros(n_C * C, dtype=np.float64),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 100},
                )
                A_opt = res.x.reshape(n_C, C)
                A_opt = A_opt - np.mean(A_opt, axis=1, keepdims=True)
                if not np.isfinite(A_opt).all():
                    raise RuntimeError("Non-finite multiclass MAP alpha.")
                self._alpha = A_opt
                G_map = g_S + K_reg @ A_opt
                lsm = log_softmax(G_map, axis=1)
                ref_nll = float(-np.mean(lsm[np.arange(n_C), y_arr]))

            self.diagnostics_ = ClassificationDiagnostics(
                n_classes=self.n_classes_,
                reg_strength=lam,
                converged=bool(res.success),
                used_fallback=False,
                train_nll_base=base_nll,
                train_nll_refined=ref_nll,
            )
        except Exception:
            self._alpha = None
            self.diagnostics_ = ClassificationDiagnostics(
                n_classes=self.n_classes_,
                reg_strength=lam,
                converged=False,
                used_fallback=True,
                train_nll_base=base_nll,
                train_nll_refined=base_nll,
            )
        return self

    def predict_proba(self, X_Q) -> np.ndarray:
        p_Q = self._base_proba(X_Q)
        if (
            self.mode == "zero"
            or self.correction_strength == 0.0
            or self._alpha is None
            or self._X_C_proc is None
            or self.preprocessor is None
            or self.kernel is None
        ):
            return p_Q

        g_S = _probs_to_logits(p_Q, eps=self.eps)
        X_Q_proc = self.preprocessor.transform(X_Q)
        K_QC = self.kernel(X_Q_proc, self._X_C_proc)
        h_Q = K_QC @ self._alpha
        g_Q = g_S + self.correction_strength * h_Q

        if self.mode == "laplace" and self.n_classes_ == 2 and self._laplace_cho is not None and self._W_diag is not None:
            from scipy.linalg import cho_solve

            lam = max(self.reg_strength, 1e-6)
            sw = np.sqrt(self._W_diag)
            # Latent variance: (1/lam) * (k(x,x) - (1/lam) k_x^T W^{1/2} B^{-1} W^{1/2} k_x)
            rhs = (sw[:, None] * K_QC.T) / lam
            sol = cho_solve(self._laplace_cho, rhs, check_finite=False)
            k_diag = self.kernel.diag(X_Q_proc) / lam
            var_Q = np.maximum(0.0, k_diag - np.sum(rhs * sol, axis=0))
            rng = np.random.default_rng(self.seed)
            eps_draws = rng.standard_normal(size=(self.laplace_draws, len(g_Q)))
            logit_draws = g_Q[None, :] + eps_draws * np.sqrt(var_Q)[None, :]
            # Average PROBABILITIES, not logits (Section 2.2)
            p1 = np.mean(expit(logit_draws), axis=0)
            p = np.stack([1.0 - p1, p1], axis=1)
            p = np.clip(p, 1e-12, 1.0)
            return p / p.sum(axis=1, keepdims=True)

        return _logits_to_probs(g_Q, self.n_classes_)


class CleanConditionalClassifier:
    """Clean S/C rotated conditional classifier averaging predictive probabilities at Q."""

    def __init__(
        self,
        base_factory: Callable[[int], BasePredictor],
        *,
        kernel_keys: Sequence[str] = ("K0", "K1", "K3"),
        mode: Literal["map", "laplace", "temp", "zero"] = "map",
        reg_strength: float = 1.0,
        correction_strength: float = 1.0,
        n_splits: int = 5,
        split_type: Literal["iid", "group", "temporal"] = "iid",
        seed: int = 42,
    ):
        self.base_factory = base_factory
        self.kernel_keys = tuple(kernel_keys)
        self.mode = mode
        self.reg_strength = float(reg_strength)
        self.correction_strength = float(correction_strength)
        self.n_splits = int(n_splits)
        self.split_type = split_type
        self.seed = int(seed)
        self.n_classes_: int = 2
        self.models_: list[OffsetLogitClassifier | TemperatureScalingClassifier] = []
        self.splits_: list[SupportCalibrationSplit] = []

    def fit(
        self,
        X_T,
        y_T: np.ndarray,
        *,
        n_classes: int | None = None,
        groups: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "CleanConditionalClassifier":
        y_arr = np.asarray(y_T, dtype=int)
        self.n_classes_ = int(n_classes) if n_classes is not None else int(np.max(y_arr) + 1)
        task = "binary" if self.n_classes_ == 2 else "multiclass"
        self.splits_ = make_sc_splits(
            len(y_arr),
            task=task,
            y=y_arr,
            n_splits=self.n_splits,
            split_type=self.split_type,
            groups=groups,
            timestamps=timestamps,
            seed=self.seed,
        )
        self.models_ = []
        is_df = hasattr(X_T, "iloc")
        for sp in self.splits_:
            X_S = X_T.iloc[sp.support_idx] if is_df else X_T[sp.support_idx]
            X_C = X_T.iloc[sp.calibration_idx] if is_df else X_T[sp.calibration_idx]
            if self.mode == "temp":
                m: OffsetLogitClassifier | TemperatureScalingClassifier = TemperatureScalingClassifier(
                    base_model=self.base_factory(self.seed + sp.fold_id)
                )
            else:
                m = OffsetLogitClassifier(
                    base_model=self.base_factory(self.seed + sp.fold_id),
                    kernel_keys=self.kernel_keys,
                    mode=self.mode,
                    reg_strength=self.reg_strength,
                    correction_strength=self.correction_strength,
                    seed=self.seed + sp.fold_id,
                )
            m.fit_support(X_S, y_arr[sp.support_idx], n_classes=self.n_classes_)
            m.condition(X_C, y_arr[sp.calibration_idx])
            self.models_.append(m)
        return self

    def predict_proba(self, X_Q) -> np.ndarray:
        probs = np.mean([m.predict_proba(X_Q) for m in self.models_], axis=0)
        probs = np.clip(probs, 1e-12, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)
