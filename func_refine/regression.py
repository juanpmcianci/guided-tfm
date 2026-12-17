"""Conditional Gaussian Process / RKHS regression refinement (Section 2.1 & 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from func_refine.base import BasePredictor
from func_refine.kernels import KernelComponent, KernelMixture, build_default_kernels
from func_refine.preprocessing import SupportPreprocessor
from func_refine.splits import SupportCalibrationSplit, make_sc_splits


def _cholesky_with_jitter(
    A: np.ndarray, base_jitter: float = 1e-6, max_tries: int = 8
) -> tuple[tuple[np.ndarray, bool], float]:
    """Scale-aware Cholesky factorization with recorded jitter escalation."""
    n = A.shape[0]
    diag_scale = float(np.mean(np.diag(A))) if n > 0 else 1.0
    scale = max(diag_scale, 1.0)
    jitter = 0.0
    try:
        return cho_factor(A, lower=True, check_finite=False), jitter
    except np.linalg.LinAlgError:
        pass

    jitter = base_jitter * scale
    for _ in range(max_tries):
        try:
            A_j = A.copy()
            A_j[np.diag_indices(n)] += jitter
            return cho_factor(A_j, lower=True, check_finite=False), jitter
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError(f"Cholesky failed even with jitter={jitter:.3e}")


@dataclass
class RegressionDiagnostics:
    jitter_used: float
    log_evidence: float
    noise_var: float
    scale_sq: float
    kernel_weights: np.ndarray
    effective_dim: float
    used_fallback: bool
    used_low_rank: bool


class ConditionalGPRegressor:
    """Strict S-conditioned GP discrepancy regressor:
        f(x) = m_S(x) + h(x),   h | S, theta ~ GP(0, k_{S,theta}),
        m_{S,C}(x) = m_S(x) + K_{xC} (K_{CC} + Gamma_C)^{-1} (y_C - m_S(X_C)).

    Supports exact Cholesky solves, Nyström/Woodbury low-rank solves, and empirical-Bayes
    marginal likelihood optimization on C (with S strictly frozen).
    """

    def __init__(
        self,
        base_model: BasePredictor,
        kernel_components: Sequence[KernelComponent] | None = None,
        *,
        kernel_keys: Sequence[str] = ("K0", "K1", "K3"),
        mode: Literal["fixed", "eb_mkl", "zero"] = "eb_mkl",
        init_scale: float = 1.0,
        init_noise: float = 0.25,
        prior_strength: float = 0.5,
        correction_strength: float = 1.0,
        max_exact_n: int = 2048,
        nystrom_rank: int | None = None,
        seed: int = 42,
    ):
        self.base_model = base_model
        self.kernel_components = list(kernel_components) if kernel_components is not None else None
        self.kernel_keys = tuple(kernel_keys)
        self.mode = mode
        self.init_scale = float(init_scale)
        self.init_noise = float(init_noise)
        self.prior_strength = float(prior_strength)
        self.correction_strength = float(correction_strength)
        self.max_exact_n = int(max_exact_n)
        self.nystrom_rank = nystrom_rank
        self.seed = int(seed)

        self.preprocessor: SupportPreprocessor | None = None
        self.kernel: KernelMixture | None = None
        self._X_C_proc: np.ndarray | None = None
        self._r_C: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._cho: tuple[np.ndarray, bool] | None = None
        self._noise_var: float = 1.0
        self._r_scale: float = 1.0
        self._use_low_rank: bool = False
        self._Z_proc: np.ndarray | None = None
        self._woodbury_L: tuple[np.ndarray, bool] | None = None
        self._woodbury_w: np.ndarray | None = None
        self.diagnostics_: RegressionDiagnostics | None = None

    def fit_support(self, X_S, y_S: np.ndarray) -> "ConditionalGPRegressor":
        """Fit base TFM, support preprocessor, and PSD kernel components strictly on S."""
        y_S_arr = np.asarray(y_S, dtype=np.float64)
        self.base_model.fit(X_S, y_S_arr)
        self.preprocessor = SupportPreprocessor()
        X_S_proc = self.preprocessor.fit_transform(X_S)

        if self.mode == "zero":
            return self

        comps = (
            self.kernel_components
            if self.kernel_components is not None
            else build_default_kernels(task="regression", include=self.kernel_keys, seed=self.seed)
        )
        self.kernel = KernelMixture(comps)
        self.kernel.fit(X_S_proc, y_S_arr)
        return self

    def log_evidence(
        self,
        theta: np.ndarray,
        K_mats: Sequence[np.ndarray],
        r_std: np.ndarray,
        include_prior: bool = True,
    ) -> float:
        """Exact Gaussian conditional log marginal likelihood on C (with optional shrinkage prior).

        theta = [logits_0, ..., logits_{M-1}, log_scale, log_noise_std]
        """
        m = len(K_mats)
        logits = theta[:m]
        log_scale = float(np.clip(theta[m], -6.0, 4.0))
        log_noise = float(np.clip(theta[m + 1], -6.0, 4.0))
        noise_var = float(np.exp(2.0 * log_noise))

        assert self.kernel is not None
        K_CC = self.kernel.combine(K_mats, logits=logits, log_scale=log_scale)
        n = len(r_std)
        A = K_CC.copy()
        A[np.diag_indices(n)] += noise_var
        try:
            cho, _ = _cholesky_with_jitter(A)
        except np.linalg.LinAlgError:
            return -1e12

        alpha = cho_solve(cho, r_std, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
        lml = -0.5 * float(r_std @ alpha) - 0.5 * logdet - 0.5 * n * np.log(2.0 * np.pi)

        if include_prior and self.prior_strength > 0.0:
            # Weak Gaussian shrinkage on centered logits, log_scale, and log_noise
            centered_logits = logits - np.mean(logits)
            reg = 0.5 * self.prior_strength * (
                float(np.sum(centered_logits ** 2))
                + (log_scale - np.log(max(self.init_scale, 1e-3))) ** 2
                + (log_noise - np.log(max(self.init_noise, 1e-3))) ** 2
            )
            lml -= reg
        return float(lml)

    def condition(self, X_C, y_C: np.ndarray) -> "ConditionalGPRegressor":
        """Condition the S-trained discrepancy prior on disjoint correction set C."""
        y_C_arr = np.asarray(y_C, dtype=np.float64)
        m_C = np.asarray(self.base_model.predict(X_C), dtype=np.float64)
        r_C = y_C_arr - m_C
        n_C = len(r_C)

        if self.mode == "zero" or self.correction_strength == 0.0 or n_C == 0:
            self._alpha = None
            self.diagnostics_ = RegressionDiagnostics(
                jitter_used=0.0,
                log_evidence=0.0,
                noise_var=float(np.var(r_C)) if n_C > 0 else 0.0,
                scale_sq=0.0,
                kernel_weights=np.array([]),
                effective_dim=0.0,
                used_fallback=False,
                used_low_rank=False,
            )
            return self

        assert self.preprocessor is not None and self.kernel is not None
        X_C_proc = self.preprocessor.transform(X_C)
        self._X_C_proc = X_C_proc
        self._r_C = r_C

        r_std_scale = float(np.std(r_C))
        if not np.isfinite(r_std_scale) or r_std_scale < 1e-12:
            self._alpha = None
            self.diagnostics_ = RegressionDiagnostics(
                jitter_used=0.0,
                log_evidence=0.0,
                noise_var=0.0,
                scale_sq=0.0,
                kernel_weights=self.kernel.weights,
                effective_dim=0.0,
                used_fallback=True,
                used_low_rank=False,
            )
            return self

        self._r_scale = r_std_scale
        r_norm = r_C / self._r_scale

        use_lr = (self.nystrom_rank is not None and self.nystrom_rank < n_C) or (n_C > self.max_exact_n)
        self._use_low_rank = use_lr

        if use_lr:
            self._condition_low_rank(X_C_proc, r_norm)
            return self

        K_mats = self.kernel.component_matrices(X_C_proc)
        m = len(K_mats)

        if self.mode == "eb_mkl":
            init_theta = np.zeros(m + 2, dtype=np.float64)
            init_theta[m] = np.log(max(self.init_scale, 1e-3))
            init_theta[m + 1] = np.log(max(self.init_noise, 1e-3))

            res = minimize(
                lambda th: -self.log_evidence(th, K_mats, r_norm, include_prior=True),
                init_theta,
                method="L-BFGS-B",
                bounds=[(-6.0, 6.0)] * m + [(-5.0, 3.0), (-5.0, 3.0)],
                options={"maxiter": 60},
            )
            best_theta = res.x if np.isfinite(res.fun) else init_theta
            self.kernel.set_params(best_theta[:m], float(best_theta[m]))
            noise_var = float(np.exp(2.0 * float(best_theta[m + 1])))
        else:
            self.kernel.set_params(np.zeros(m, dtype=np.float64), np.log(max(self.init_scale, 1e-6)))
            noise_var = float(self.init_noise ** 2)

        self._noise_var = noise_var
        K_CC = self.kernel.combine(K_mats)
        A = K_CC.copy()
        A[np.diag_indices(n_C)] += noise_var

        try:
            cho, jitter = _cholesky_with_jitter(A)
            alpha = cho_solve(cho, r_norm, check_finite=False)
            if not np.isfinite(alpha).all():
                raise np.linalg.LinAlgError("Non-finite alpha.")
            self._cho = cho
            self._alpha = alpha
            logdet = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
            lml = -0.5 * float(r_norm @ alpha) - 0.5 * logdet - 0.5 * n_C * np.log(2.0 * np.pi)
            # Effective dimension = tr(K (K + noise I)^{-1})
            eigs = np.linalg.eigvalsh(K_CC / max(noise_var, 1e-12))
            eigs = np.maximum(eigs, 0.0)
            eff_dim = float(np.sum(eigs / (1.0 + eigs)))
            self.diagnostics_ = RegressionDiagnostics(
                jitter_used=jitter,
                log_evidence=float(lml),
                noise_var=noise_var * (self._r_scale ** 2),
                scale_sq=self.kernel.scale_sq * (self._r_scale ** 2),
                kernel_weights=self.kernel.weights.copy(),
                effective_dim=eff_dim,
                used_fallback=False,
                used_low_rank=False,
            )
        except np.linalg.LinAlgError:
            self._alpha = None
            self._cho = None
            self.diagnostics_ = RegressionDiagnostics(
                jitter_used=float("nan"),
                log_evidence=float("-inf"),
                noise_var=noise_var * (self._r_scale ** 2),
                scale_sq=self.kernel.scale_sq * (self._r_scale ** 2),
                kernel_weights=self.kernel.weights.copy(),
                effective_dim=0.0,
                used_fallback=True,
                used_low_rank=False,
            )
        return self

    def _condition_low_rank(self, X_C_proc: np.ndarray, r_norm: np.ndarray) -> None:
        """Nyström / Woodbury feature-space solve for large n_C or explicit rank truncation."""
        assert self.kernel is not None
        n_C = len(r_norm)
        rank = min(n_C, self.nystrom_rank if self.nystrom_rank is not None else min(256, self.max_exact_n))
        rng = np.random.default_rng(self.seed)
        ind_idx = rng.choice(n_C, size=rank, replace=False)
        Z = X_C_proc[ind_idx]
        self._Z_proc = Z

        # If eb_mkl, tune on the inducing subset so cost stays O(rank^3)
        K_ZZ_mats = self.kernel.component_matrices(Z)
        m = len(K_ZZ_mats)
        if self.mode == "eb_mkl":
            init_theta = np.zeros(m + 2, dtype=np.float64)
            init_theta[m] = np.log(max(self.init_scale, 1e-3))
            init_theta[m + 1] = np.log(max(self.init_noise, 1e-3))
            res = minimize(
                lambda th: -self.log_evidence(th, K_ZZ_mats, r_norm[ind_idx], include_prior=True),
                init_theta,
                method="L-BFGS-B",
                bounds=[(-6.0, 6.0)] * m + [(-5.0, 3.0), (-5.0, 3.0)],
                options={"maxiter": 40},
            )
            best_theta = res.x if np.isfinite(res.fun) else init_theta
            self.kernel.set_params(best_theta[:m], float(best_theta[m]))
            noise_var = float(np.exp(2.0 * float(best_theta[m + 1])))
        else:
            self.kernel.set_params(np.zeros(m, dtype=np.float64), np.log(max(self.init_scale, 1e-6)))
            noise_var = float(self.init_noise ** 2)

        self._noise_var = noise_var
        K_ZZ = self.kernel.combine(K_ZZ_mats)
        K_CZ = self.kernel(X_C_proc, Z)

        # Solve (noise_var * K_ZZ + K_CZ^T K_CZ) w = K_CZ^T r_norm
        M = noise_var * K_ZZ + (K_CZ.T @ K_CZ)
        try:
            cho_M, jitter = _cholesky_with_jitter(M)
            w = cho_solve(cho_M, K_CZ.T @ r_norm, check_finite=False)
            self._woodbury_L = cho_M
            self._woodbury_w = w
            self._alpha = None
            self.diagnostics_ = RegressionDiagnostics(
                jitter_used=jitter,
                log_evidence=float("nan"),
                noise_var=noise_var * (self._r_scale ** 2),
                scale_sq=self.kernel.scale_sq * (self._r_scale ** 2),
                kernel_weights=self.kernel.weights.copy(),
                effective_dim=float(rank),
                used_fallback=False,
                used_low_rank=True,
            )
        except np.linalg.LinAlgError:
            self._woodbury_w = None
            self.diagnostics_ = RegressionDiagnostics(
                jitter_used=float("nan"),
                log_evidence=float("-inf"),
                noise_var=noise_var * (self._r_scale ** 2),
                scale_sq=self.kernel.scale_sq * (self._r_scale ** 2),
                kernel_weights=self.kernel.weights.copy(),
                effective_dim=0.0,
                used_fallback=True,
                used_low_rank=True,
            )

    def predict(
        self, X_Q, *, return_dist: bool = False, include_obs_noise: bool = True
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict conditional posterior mean (and optionally variance) on queries X_Q."""
        m_Q = np.asarray(self.base_model.predict(X_Q), dtype=np.float64)
        if self.mode == "zero" or self.correction_strength == 0.0:
            if return_dist:
                return m_Q, np.zeros_like(m_Q)
            return m_Q

        if self._use_low_rank:
            if self._woodbury_w is None or self._Z_proc is None or self.preprocessor is None or self.kernel is None:
                if return_dist:
                    return m_Q, np.full_like(m_Q, self._noise_var * (self._r_scale ** 2))
                return m_Q
            X_Q_proc = self.preprocessor.transform(X_Q)
            K_QZ = self.kernel(X_Q_proc, self._Z_proc)
            delta = (K_QZ @ self._woodbury_w) * self._r_scale
            mean = m_Q + self.correction_strength * delta
            if not return_dist:
                return mean
            assert self._woodbury_L is not None
            # Approximate latent variance under Nyström
            k_diag = self.kernel.diag(X_Q_proc)
            K_ZZ = self.kernel(self._Z_proc)
            cho_Z, _ = _cholesky_with_jitter(K_ZZ)
            v_prior = np.sum(K_QZ * cho_solve(cho_Z, K_QZ.T, check_finite=False).T, axis=1)
            v_post = self._noise_var * np.sum(
                K_QZ * cho_solve(self._woodbury_L, K_QZ.T, check_finite=False).T, axis=1
            )
            latent_var = np.maximum(0.0, (k_diag - v_prior + v_post)) * (self._r_scale ** 2)
            if include_obs_noise:
                latent_var = latent_var + self._noise_var * (self._r_scale ** 2)
            return mean, latent_var

        if self._alpha is None or self._X_C_proc is None or self.preprocessor is None or self.kernel is None:
            if return_dist:
                return m_Q, np.full_like(m_Q, self._noise_var * (self._r_scale ** 2))
            return m_Q

        X_Q_proc = self.preprocessor.transform(X_Q)
        K_QC = self.kernel(X_Q_proc, self._X_C_proc)
        delta = (K_QC @ self._alpha) * self._r_scale
        mean = m_Q + self.correction_strength * delta
        if not return_dist:
            return mean

        assert self._cho is not None
        V = cho_solve(self._cho, K_QC.T, check_finite=False)
        k_diag = self.kernel.diag(X_Q_proc)
        latent_var = np.maximum(0.0, k_diag - np.sum(K_QC * V.T, axis=1)) * (self._r_scale ** 2)
        if include_obs_noise:
            latent_var = latent_var + self._noise_var * (self._r_scale ** 2)
        return mean, latent_var


class CleanConditionalRegressor:
    """Clean S/C rotated conditional estimator (Section 2.3).

    Constructs lawful S/C splits inside T, fits each fold's base TFM + kernel strictly on S,
    conditions on disjoint C, and averages the corrected predictive distributions at Q.
    """

    def __init__(
        self,
        base_factory: Callable[[int], BasePredictor],
        *,
        kernel_keys: Sequence[str] = ("K0", "K1", "K3"),
        mode: Literal["fixed", "eb_mkl", "zero"] = "eb_mkl",
        n_splits: int = 5,
        split_type: Literal["iid", "group", "temporal"] = "iid",
        init_scale: float = 1.0,
        init_noise: float = 0.25,
        prior_strength: float = 0.5,
        correction_strength: float = 1.0,
        max_exact_n: int = 2048,
        seed: int = 42,
    ):
        self.base_factory = base_factory
        self.kernel_keys = tuple(kernel_keys)
        self.mode = mode
        self.n_splits = int(n_splits)
        self.split_type = split_type
        self.init_scale = float(init_scale)
        self.init_noise = float(init_noise)
        self.prior_strength = float(prior_strength)
        self.correction_strength = float(correction_strength)
        self.max_exact_n = int(max_exact_n)
        self.seed = int(seed)
        self.models_: list[ConditionalGPRegressor] = []
        self.splits_: list[SupportCalibrationSplit] = []

    def fit(
        self,
        X_T,
        y_T: np.ndarray,
        *,
        groups: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "CleanConditionalRegressor":
        y_arr = np.asarray(y_T, dtype=np.float64)
        self.splits_ = make_sc_splits(
            len(y_arr),
            task="regression",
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
            m = ConditionalGPRegressor(
                base_model=self.base_factory(self.seed + sp.fold_id),
                kernel_keys=self.kernel_keys,
                mode=self.mode,
                init_scale=self.init_scale,
                init_noise=self.init_noise,
                prior_strength=self.prior_strength,
                correction_strength=self.correction_strength,
                max_exact_n=self.max_exact_n,
                seed=self.seed + sp.fold_id,
            )
            m.fit_support(X_S, y_arr[sp.support_idx])
            m.condition(X_C, y_arr[sp.calibration_idx])
            self.models_.append(m)
        return self

    def predict(self, X_Q, *, return_dist: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        means = []
        variances = []
        for m in self.models_:
            if return_dist:
                mu, var = m.predict(X_Q, return_dist=True)
                means.append(mu)
                variances.append(var)
            else:
                means.append(m.predict(X_Q, return_dist=False))
        mean_avg = np.mean(means, axis=0)
        if not return_dist:
            return mean_avg
        # Law of total variance for equal-weight Gaussian mixture
        var_avg = np.mean(variances, axis=0) + np.var(means, axis=0)
        return mean_avg, var_avg
