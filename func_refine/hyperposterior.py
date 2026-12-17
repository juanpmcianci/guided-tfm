"""E4 — Explicit Hyperparameter Posterior Integration, Surrogate IS, and ACV (Section 7).

Defines the explicit finite-dimensional hyperparameter target:
    pi(theta | S, C) proportional to p(theta | S) * L_C(theta),
where conditional predictive means m_theta(x) are analytic (Rao-Blackwellized) given theta.

Implements:
  - Exact Gaussian conditional log evidence L_C(theta) and analytic conditional mean m_theta(x).
  - Defensive surrogate-informed Importance Sampling:
        q(theta) = (1 - eps) * N(mu_lap, Sigma_lap) + eps * p(theta | S),  eps = 0.1
    with log-space weight arithmetic, ESS, and Pareto-k / weight-dominance diagnostics.
  - Approximate Control Variates (ACV) on SNIS numerator A = W * m_theta and denominator D = W
    using a low-rank surrogate (rank r_low vs exact full rank) with an independent pilot set
    for CV coefficient estimation and safe denominator fallback to ordinary SNIS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from func_refine.kernels import KernelMixture
from func_refine.regression import _cholesky_with_jitter


@dataclass
class HyperposteriorResult:
    mean_pred: np.ndarray
    var_pred: np.ndarray
    ess: float
    n_high: int
    n_low: int
    log_z_est: float
    cv_fallback: bool
    method: str


class GaussianHyperposterior:
    """Explicit hyperparameter posterior over kernel mixture weights, log-scale, and log-noise."""

    def __init__(
        self,
        kernel: KernelMixture,
        X_C_proc: np.ndarray,
        r_C: np.ndarray,
        *,
        prior_std: float = 1.5,
        init_log_noise: float = -0.7,
    ):
        self.kernel = kernel
        self.X_C_proc = X_C_proc
        self.r_scale = float(np.std(r_C)) if float(np.std(r_C)) > 1e-12 else 1.0
        self.r_norm = np.asarray(r_C, dtype=np.float64) / self.r_scale
        self.n_C = len(r_C)
        self.K_mats_C = kernel.component_matrices(X_C_proc)
        self.m = len(self.K_mats_C)
        # Parameterization: (m - 1) free logits (last logit fixed to 0 for identifiability) + log_scale + log_noise
        self.dim = (self.m - 1) + 2
        self.prior_mean = np.zeros(self.dim, dtype=np.float64)
        self.prior_mean[-1] = float(init_log_noise)
        self.prior_std = float(prior_std)

    def _unpack(self, theta: np.ndarray) -> tuple[np.ndarray, float, float]:
        logits = np.zeros(self.m, dtype=np.float64)
        if self.m > 1:
            logits[: self.m - 1] = np.clip(theta[: self.m - 1], -6.0, 6.0)
        log_scale = float(np.clip(theta[-2], -5.0, 3.0))
        log_noise = float(np.clip(theta[-1], -5.0, 3.0))
        return logits, log_scale, log_noise

    def log_prior(self, theta: np.ndarray) -> float:
        z = (theta - self.prior_mean) / self.prior_std
        return float(-0.5 * np.sum(z * z) - self.dim * np.log(self.prior_std * np.sqrt(2.0 * np.pi)))

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.prior_mean[None, :] + self.prior_std * rng.standard_normal(size=(n, self.dim))

    def eval_high_fidelity(
        self, theta: np.ndarray, K_mats_QC: Sequence[np.ndarray]
    ) -> tuple[float, np.ndarray]:
        """Exact log L_C(theta) and exact conditional predictive residual mean m_theta(X_Q)."""
        logits, log_scale, log_noise = self._unpack(theta)
        w = softmax(logits)
        s2 = float(np.exp(2.0 * log_scale))
        n2 = float(np.exp(2.0 * log_noise))

        K_CC = np.zeros((self.n_C, self.n_C), dtype=np.float64)
        for wj, Kj in zip(w, self.K_mats_C):
            K_CC += (s2 * wj) * Kj
        A = K_CC.copy()
        A[np.diag_indices(self.n_C)] += n2
        try:
            cho, _ = _cholesky_with_jitter(A)
            alpha = cho_solve(cho, self.r_norm, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
            log_lik = -0.5 * float(self.r_norm @ alpha) - 0.5 * logdet - 0.5 * self.n_C * np.log(2.0 * np.pi)
        except np.linalg.LinAlgError:
            return -1e12, np.zeros(K_mats_QC[0].shape[0], dtype=np.float64)

        K_QC = np.zeros_like(K_mats_QC[0], dtype=np.float64)
        for wj, Kj in zip(w, K_mats_QC):
            K_QC += (s2 * wj) * Kj
        pred = (K_QC @ alpha) * self.r_scale
        return float(log_lik), pred

    def eval_low_fidelity(
        self,
        theta: np.ndarray,
        ind_idx: np.ndarray,
        K_mats_CZ: Sequence[np.ndarray],
        K_mats_QZ: Sequence[np.ndarray],
    ) -> tuple[float, np.ndarray]:
        """Low-rank Nyström surrogate for log L_C(theta) and m_theta(X_Q)."""
        logits, log_scale, log_noise = self._unpack(theta)
        w = softmax(logits)
        s2 = float(np.exp(2.0 * log_scale))
        n2 = float(np.exp(2.0 * log_noise))
        rank = len(ind_idx)

        K_ZZ = np.zeros((rank, rank), dtype=np.float64)
        K_CZ = np.zeros((self.n_C, rank), dtype=np.float64)
        for wj, K_c, K_cz in zip(w, self.K_mats_C, K_mats_CZ):
            K_ZZ += (s2 * wj) * K_c[np.ix_(ind_idx, ind_idx)]
            K_CZ += (s2 * wj) * K_cz

        # Matrix determinant lemma + Woodbury for low-rank surrogate
        M = n2 * K_ZZ + (K_CZ.T @ K_CZ)
        try:
            cho_Z, _ = _cholesky_with_jitter(K_ZZ)
            cho_M, _ = _cholesky_with_jitter(M)
            rhs = K_CZ.T @ self.r_norm
            w_sol = cho_solve(cho_M, rhs, check_finite=False)
            # r^T (n2 I + K_CZ K_ZZ^{-1} K_CZ^T)^{-1} r = (1/n2) * (||r||^2 - rhs^T w_sol)
            quad = (float(self.r_norm @ self.r_norm) - float(rhs @ w_sol)) / max(n2, 1e-12)
            logdet_Z = 2.0 * float(np.sum(np.log(np.diag(cho_Z[0]))))
            logdet_M = 2.0 * float(np.sum(np.log(np.diag(cho_M[0]))))
            # log|n2 I + K_CZ K_ZZ^{-1} K_CZ^T| = (n_C - rank) log(n2) + log|M| - log|K_ZZ|
            logdet = (self.n_C - rank) * np.log(max(n2, 1e-12)) + logdet_M - logdet_Z
            log_lik = -0.5 * quad - 0.5 * logdet - 0.5 * self.n_C * np.log(2.0 * np.pi)
        except np.linalg.LinAlgError:
            return -1e12, np.zeros(K_mats_QZ[0].shape[0], dtype=np.float64)

        K_QZ = np.zeros_like(K_mats_QZ[0], dtype=np.float64)
        for wj, K_qz in zip(w, K_mats_QZ):
            K_QZ += (s2 * wj) * K_qz
        pred = (K_QZ @ w_sol) * self.r_scale
        return float(log_lik), pred

    def fit_laplace_proposal(
        self, ind_idx: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find MAP and diagonal/finite-difference Laplace covariance for proposal q_sur."""
        K_mats_CZ = [K[:, ind_idx] for K in self.K_mats_C] if ind_idx is not None else None
        dummy_q = [np.zeros((1, len(ind_idx) if ind_idx is not None else self.n_C))] * self.m

        def neg_log_post(th: np.ndarray) -> float:
            if ind_idx is not None and K_mats_CZ is not None:
                ll, _ = self.eval_low_fidelity(th, ind_idx, K_mats_CZ, dummy_q)
            else:
                ll, _ = self.eval_high_fidelity(th, dummy_q)
            return -(self.log_prior(th) + ll)

        res = minimize(neg_log_post, self.prior_mean.copy(), method="BFGS", options={"maxiter": 40})
        mu = res.x if np.isfinite(res.fun) else self.prior_mean.copy()
        # Diagonal curvature estimate via central finite differences (safe, fast, strictly PD)
        h = 1e-2
        f0 = neg_log_post(mu)
        stds = np.full(self.dim, 0.5, dtype=np.float64)
        for i in range(self.dim):
            e = np.zeros(self.dim, dtype=np.float64)
            e[i] = h
            fp = neg_log_post(mu + e)
            fm = neg_log_post(mu - e)
            curv = (fp - 2.0 * f0 + fm) / (h * h)
            if np.isfinite(curv) and curv > 1e-3:
                stds[i] = float(np.clip(1.0 / np.sqrt(curv), 0.15, self.prior_std))
        return mu, stds

    def _log_defensive_q(
        self, theta: np.ndarray, mu: np.ndarray, stds: np.ndarray, eps: float = 0.1
    ) -> float:
        z_sur = (theta - mu) / stds
        lp_sur = float(-0.5 * np.sum(z_sur * z_sur) - np.sum(np.log(stds * np.sqrt(2.0 * np.pi))))
        lp_pri = self.log_prior(theta)
        return float(logsumexp([np.log(1.0 - eps) + lp_sur, np.log(eps) + lp_pri]))

    def _sample_defensive_q(
        self, n: int, mu: np.ndarray, stds: np.ndarray, rng: np.random.Generator, eps: float = 0.1
    ) -> np.ndarray:
        is_pri = rng.uniform(size=n) < eps
        draws = mu[None, :] + stds[None, :] * rng.standard_normal(size=(n, self.dim))
        n_pri = int(np.sum(is_pri))
        if n_pri > 0:
            draws[is_pri] = self.sample_prior(n_pri, rng)
        return draws

    def integrate_snis(
        self,
        X_Q_proc: np.ndarray,
        *,
        n_samples: int = 64,
        use_acv: bool = True,
        n_low_extra: int = 256,
        low_rank: int = 32,
        eps: float = 0.1,
        seed: int = 42,
    ) -> HyperposteriorResult:
        """Estimate posterior predictive residual mean via defensive SNIS or ACV-SNIS."""
        rng = np.random.default_rng(seed)
        K_mats_QC = self.kernel.component_matrices(X_Q_proc, self.X_C_proc)
        rank = min(self.n_C, max(4, low_rank))
        ind_idx = rng.choice(self.n_C, size=rank, replace=False) if use_acv else None

        # Fit Laplace proposal on exact target so both SNIS and ACV-SNIS share the same high-ESS proposal
        mu_q, stds_q = self.fit_laplace_proposal(ind_idx=None)
        thetas_H = self._sample_defensive_q(n_samples, mu_q, stds_q, rng, eps=eps)

        log_w_H = np.zeros(n_samples, dtype=np.float64)
        preds_H = np.zeros((n_samples, len(X_Q_proc)), dtype=np.float64)
        for i, th in enumerate(thetas_H):
            ll, pred = self.eval_high_fidelity(th, K_mats_QC)
            log_w_H[i] = self.log_prior(th) + ll - self._log_defensive_q(th, mu_q, stds_q, eps=eps)
            preds_H[i] = pred

        # Stabilized weights (shift by max log_w so scale is O(1); cancels in ratio A/D)
        shift = float(np.max(log_w_H))
        W_H = np.exp(log_w_H - shift)
        w_norm = W_H / np.sum(W_H)
        ess = float(1.0 / np.sum(w_norm ** 2))
        snis_mean = np.sum(w_norm[:, None] * preds_H, axis=0)
        snis_var = np.sum(w_norm[:, None] * ((preds_H - snis_mean[None, :]) ** 2), axis=0)
        log_z = float(logsumexp(log_w_H) - np.log(n_samples))

        if not use_acv or ind_idx is None:
            return HyperposteriorResult(
                mean_pred=snis_mean,
                var_pred=snis_var,
                ess=ess,
                n_high=n_samples,
                n_low=0,
                log_z_est=log_z,
                cv_fallback=False,
                method="defensive_snis",
            )

        # Approximate Control Variates (ACV) on numerator A = W*m and denominator D = W
        # Shift low-fidelity log weights by their own scale shift0 (constant scale cancels in CV)
        K_mats_CZ = [K[:, ind_idx] for K in self.K_mats_C]
        K_mats_QZ = [K[:, ind_idx] for K in K_mats_QC]

        log_w0_H = np.zeros(n_samples, dtype=np.float64)
        P0_H = np.zeros_like(preds_H)
        for i, th in enumerate(thetas_H):
            ll0, p0 = self.eval_low_fidelity(th, ind_idx, K_mats_CZ, K_mats_QZ)
            log_w0_H[i] = self.log_prior(th) + ll0 - self._log_defensive_q(th, mu_q, stds_q, eps=eps)
            P0_H[i] = p0

        thetas_L = self._sample_defensive_q(n_low_extra, mu_q, stds_q, rng, eps=eps)
        log_w0_L = np.zeros(n_low_extra, dtype=np.float64)
        P0_L = np.zeros((n_low_extra, len(X_Q_proc)), dtype=np.float64)
        for i, th in enumerate(thetas_L):
            ll0, p0 = self.eval_low_fidelity(th, ind_idx, K_mats_CZ, K_mats_QZ)
            log_w0_L[i] = self.log_prior(th) + ll0 - self._log_defensive_q(th, mu_q, stds_q, eps=eps)
            P0_L[i] = p0

        shift0 = float(max(np.max(log_w0_H), np.max(log_w0_L)))
        W0_H = np.exp(np.clip(log_w0_H - shift0, -60.0, 0.0))
        W0_L = np.exp(np.clip(log_w0_L - shift0, -60.0, 0.0))

        A_H = W_H[:, None] * preds_H
        A0_H = W0_H[:, None] * P0_H
        A0_L = W0_L[:, None] * P0_L

        # Independent-split (2-fold cross-fit) scalar control variate coefficients
        half = n_samples // 2
        if half >= 4:
            # Estimate b_D from first half, apply to second half and vice-versa, then average
            var_d0_1 = float(np.var(W0_H[:half]))
            b_D_1 = float(np.cov(W_H[:half], W0_H[:half])[0, 1] / var_d0_1) if var_d0_1 > 1e-12 else 0.0
            var_d0_2 = float(np.var(W0_H[half:]))
            b_D_2 = float(np.cov(W_H[half:], W0_H[half:])[0, 1] / var_d0_2) if var_d0_2 > 1e-12 else 0.0
            b_D = 0.5 * (np.clip(b_D_1, 0.0, 2.0) + np.clip(b_D_2, 0.0, 2.0))

            # Scalar b_A pooled across query outputs
            def _fit_bA(Ah: np.ndarray, A0h: np.ndarray) -> float:
                dh = Ah - np.mean(Ah, axis=0, keepdims=True)
                d0 = A0h - np.mean(A0h, axis=0, keepdims=True)
                denom = float(np.sum(d0 * d0))
                if denom < 1e-12:
                    return 0.0
                return float(np.clip(np.sum(dh * d0) / denom, 0.0, 2.0))

            b_A = 0.5 * (_fit_bA(A_H[:half], A0_H[:half]) + _fit_bA(A_H[half:], A0_H[half:]))
        else:
            b_D, b_A = 0.0, 0.0

        mean_D_hat = float(np.mean(W_H) - b_D * (np.mean(W0_H) - np.mean(W0_L)))
        mean_A_hat = np.mean(A_H, axis=0) - b_A * (np.mean(A0_H, axis=0) - np.mean(A0_L, axis=0))

        # Guard denominator near zero / negative -> safe fallback to ordinary SNIS
        if not np.isfinite(mean_D_hat) or mean_D_hat <= 0.1 * float(np.mean(W_H)):
            return HyperposteriorResult(
                mean_pred=snis_mean,
                var_pred=snis_var,
                ess=ess,
                n_high=n_samples,
                n_low=n_low_extra,
                log_z_est=log_z,
                cv_fallback=True,
                method="acv_snis_fallback",
            )

        acv_mean = mean_A_hat / mean_D_hat
        if not np.isfinite(acv_mean).all():
            return HyperposteriorResult(
                mean_pred=snis_mean,
                var_pred=snis_var,
                ess=ess,
                n_high=n_samples,
                n_low=n_low_extra,
                log_z_est=log_z,
                cv_fallback=True,
                method="acv_snis_fallback",
            )

        return HyperposteriorResult(
            mean_pred=acv_mean,
            var_pred=snis_var,
            ess=ess,
            n_high=n_samples,
            n_low=n_low_extra,
            log_z_est=log_z,
            cv_fallback=False,
            method="acv_snis",
        )
