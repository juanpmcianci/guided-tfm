"""Cross-fitted practical functional refinement & nested-OOF stacking (Section 2.3 & E2a).

Unlike the clean single-split S/C estimator (which holds out 20% of data from the base TFM
per fold), the cross-fitted practical estimator:
  1. Fits a K-fold bagged frozen base TFM (matching TabArena's BAG_L1 protocol), obtaining
     100% leakage-free OOF predictions m_OOF(X_T) on ALL N training rows AND bagged test
     predictions m_bag(X_Q) = (1/K) sum_k m_k(X_Q).
  2. Fits adaptive functional covariance corrections (K0, K1, K2, K3, and optional K4 TFM
     embeddings) on the OOF residuals.
  3. CRITICAL LEAKAGE GUARD: Evaluates correction strength alpha (including alpha=0 = exact
     bagged base TFM!) strictly out-of-fold at the *outer-of-inner* level: for each fold j,
     the discrepancy corrector is conditioned on T \\ F_j and scored on F_j. We NEVER score
     a correction on the same OOF residuals it was fitted on.
  4. Applies conservative safe-fallback shrinkage: if nested-OOF loss does not beat alpha=0
     by a minimum margin, alpha = 0 (exact recovery of bagged base TFM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

from func_refine.base import BasePredictor
from func_refine.classification import _logits_to_probs, _probs_to_logits
from func_refine.kernels import (
    EmbeddingRBFKernel,
    KernelMixture,
    SparseAdditiveKernel,
    SupervisedTreeKernel,
    build_default_kernels,
)
from func_refine.preprocessing import SupportPreprocessor
from func_refine.regression import _cholesky_with_jitter
from func_refine.splits import SupportCalibrationSplit, make_sc_splits


@dataclass
class CrossFittedDiagnostics:
    n_folds: int
    base_oof_loss: float
    refined_nested_oof_loss: float
    selected_alpha: float
    selected_mode: str
    kernel_weights: np.ndarray
    effective_dim: float
    used_k4: bool
    abstained: bool


class CrossFittedFuncRefineRegressor:
    """Practical K-fold bagged TFM + nested-OOF-validated adaptive functional GP refinement."""

    def __init__(
        self,
        base_factory: Callable[[int], BasePredictor],
        *,
        full_base_factory: Callable[[int], BasePredictor] | None = None,
        kernel_keys: Sequence[str] = ("K0", "K1", "K2", "K3"),
        use_k4_embeddings: bool = True,
        use_resid_targeted_kernels: bool = True,
        refit_full_base: bool = True,
        n_splits: int = 5,
        split_type: Literal["iid", "group", "temporal"] = "iid",
        max_exact_n: int = 2048,
        nystrom_rank: int = 256,
        min_rel_improve: float = 0.0005,
        prior_strength: float = 0.5,
        init_log_scale: float = -1.2,
        init_log_noise: float = 0.0,
        seed: int = 42,
    ):
        self.base_factory = base_factory
        self.full_base_factory = full_base_factory
        self.kernel_keys = tuple(kernel_keys)
        self.use_k4_embeddings = bool(use_k4_embeddings)
        self.use_resid_targeted_kernels = bool(use_resid_targeted_kernels)
        self.refit_full_base = bool(refit_full_base)
        self.n_splits = int(n_splits)
        self.split_type = split_type
        self.max_exact_n = int(max_exact_n)
        self.nystrom_rank = int(nystrom_rank)
        self.min_rel_improve = float(min_rel_improve)
        self.prior_strength = float(prior_strength)
        self.init_log_scale = float(init_log_scale)
        self.init_log_noise = float(init_log_noise)
        self.seed = int(seed)

        self.base_models_: list[BasePredictor] = []
        self.full_base_model_: BasePredictor | None = None
        self.splits_: list[SupportCalibrationSplit] = []
        self.oof_base_: np.ndarray | None = None
        self.alpha_: float = 0.0
        self.prep_: SupportPreprocessor | None = None
        self.kernel_: KernelMixture | None = None
        self.k4_kernel_: EmbeddingRBFKernel | None = None
        self._k4_weight_: float = 0.0
        self._X_train_proc: np.ndarray | None = None
        self._E_train: np.ndarray | None = None
        self._gp_alpha: np.ndarray | None = None
        self._r_scale: float = 1.0
        self._use_low_rank: bool = False
        self._Z_idx: np.ndarray | None = None
        self._woodbury_w: np.ndarray | None = None
        self.diagnostics_: CrossFittedDiagnostics | None = None

    def _fit_gp_on_residuals(
        self,
        X_tr_p: np.ndarray,
        y_tr: np.ndarray,
        r_tr: np.ndarray,
        E_tr: np.ndarray | None,
        seed: int,
    ) -> tuple[KernelMixture, EmbeddingRBFKernel | None, np.ndarray | None, float, float, bool, np.ndarray | None, np.ndarray | None]:
        """Fit EB-MKL GP on (X_tr_p, r_tr) with exact or Nyström/Woodbury solve."""
        n = len(r_tr)
        r_scale = float(np.std(r_tr))
        if not np.isfinite(r_scale) or r_scale < 1e-12:
            comps = build_default_kernels(task="regression", include=self.kernel_keys, seed=seed)
            km = KernelMixture(comps).fit(X_tr_p, y_tr)
            return km, None, None, 1.0, 1.0, False, None, None

        r_norm = r_tr / r_scale
        comps = build_default_kernels(task="regression", include=self.kernel_keys, seed=seed)
        km = KernelMixture(comps).fit(X_tr_p, y_tr)
        # Discrepancy-targeted covariance components fitted strictly on the training residuals r_tr
        if self.use_resid_targeted_kernels:
            k2_res = SparseAdditiveKernel(top_k=32, length_scale_mult=1.0, name="K2_resid").fit(X_tr_p, r_norm)
            k3_res = SupervisedTreeKernel(task="regression", seed=seed + 77, name="K3_resid").fit(X_tr_p, r_norm)
            km.components.extend([k2_res, k3_res])
            km.n_components = len(km.components)
            km.logits = np.zeros(km.n_components, dtype=np.float64)

        k4: EmbeddingRBFKernel | None = None
        if E_tr is not None and len(E_tr) == n and E_tr.shape[1] > 0:
            k4 = EmbeddingRBFKernel(length_scale_mult=1.0, name="K4_tfm_emb").fit(E_tr, y_tr)

        use_lr = n > self.max_exact_n
        if use_lr:
            rng = np.random.default_rng(seed)
            rank = min(n, self.nystrom_rank)
            z_idx = rng.choice(n, size=rank, replace=False)
            Z_p = X_tr_p[z_idx]
            K_mats = km.component_matrices(Z_p)
            if k4 is not None and E_tr is not None:
                K_mats.append(k4(E_tr[z_idx]))
            r_eb = r_norm[z_idx]
        else:
            z_idx = None
            K_mats = km.component_matrices(X_tr_p)
            if k4 is not None and E_tr is not None:
                K_mats.append(k4(E_tr))
            r_eb = r_norm

        m = len(K_mats)
        n_eb = len(r_eb)

        def neg_lml(theta: np.ndarray) -> float:
            logits = theta[:m]
            w = softmax(logits)
            log_s = float(np.clip(theta[m], -5.0, 3.0))
            log_n = float(np.clip(theta[m + 1], -5.0, 3.0))
            s2 = float(np.exp(2.0 * log_s))
            n2 = float(np.exp(2.0 * log_n))
            K = np.zeros((n_eb, n_eb), dtype=np.float64)
            for wj, Kj in zip(w, K_mats):
                K += (s2 * wj) * Kj
            K[np.diag_indices(n_eb)] += n2
            try:
                cho, _ = _cholesky_with_jitter(K)
            except np.linalg.LinAlgError:
                return 1e12
            a = cho_solve(cho, r_eb, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
            lml = -0.5 * float(r_eb @ a) - 0.5 * logdet - 0.5 * n_eb * np.log(2.0 * np.pi)
            c_logits = logits - np.mean(logits)
            reg = 0.5 * self.prior_strength * (
                float(np.sum(c_logits ** 2))
                + (log_s - self.init_log_scale) ** 2
                + (log_n - self.init_log_noise) ** 2
            )
            return float(-(lml - reg))

        init_th = np.zeros(m + 2, dtype=np.float64)
        init_th[m] = self.init_log_scale
        init_th[m + 1] = self.init_log_noise
        res = minimize(
            neg_lml,
            init_th,
            method="L-BFGS-B",
            bounds=[(-6.0, 6.0)] * m + [(-5.0, 3.0), (-5.0, 3.0)],
            options={"maxiter": 50},
        )
        best = res.x if np.isfinite(res.fun) else init_th
        w_all = softmax(best[:m])
        s2 = float(np.exp(2.0 * float(best[m])))
        n2 = float(np.exp(2.0 * float(best[m + 1])))

        # Store weights cleanly on km (and k4 weight separately)
        km._raw_weights_all = w_all  # type: ignore[attr-defined]
        km._raw_scale_sq = s2  # type: ignore[attr-defined]
        km.set_params(best[: km.n_components], float(best[m]))

        if not use_lr:
            K_full = np.zeros((n, n), dtype=np.float64)
            for wj, Kj in zip(w_all, K_mats):
                K_full += (s2 * wj) * Kj
            A = K_full.copy()
            A[np.diag_indices(n)] += n2
            try:
                cho, _ = _cholesky_with_jitter(A)
                gp_alpha = cho_solve(cho, r_norm, check_finite=False)
            except np.linalg.LinAlgError:
                gp_alpha = None
            return km, k4, gp_alpha, r_scale, n2, False, None, None

        # Low-rank Woodbury solve
        assert z_idx is not None
        K_ZZ = np.zeros((len(z_idx), len(z_idx)), dtype=np.float64)
        for wj, Kj in zip(w_all, K_mats):
            K_ZZ += (s2 * wj) * Kj
        K_CZ_mats = km.component_matrices(X_tr_p, X_tr_p[z_idx])
        if k4 is not None and E_tr is not None:
            K_CZ_mats.append(k4(E_tr, E_tr[z_idx]))
        K_CZ = np.zeros((n, len(z_idx)), dtype=np.float64)
        for wj, Kj in zip(w_all, K_CZ_mats):
            K_CZ += (s2 * wj) * Kj
        M = n2 * K_ZZ + (K_CZ.T @ K_CZ)
        try:
            cho_M, _ = _cholesky_with_jitter(M)
            w_lr = cho_solve(cho_M, K_CZ.T @ r_norm, check_finite=False)
        except np.linalg.LinAlgError:
            w_lr = None
        return km, k4, None, r_scale, n2, True, z_idx, w_lr

    @staticmethod
    def _eval_gp_delta(
        km: KernelMixture,
        k4: EmbeddingRBFKernel | None,
        X_ref: np.ndarray,
        E_ref: np.ndarray | None,
        X_q: np.ndarray,
        E_q: np.ndarray | None,
        gp_alpha: np.ndarray | None,
        r_scale: float,
        use_lr: bool,
        z_idx: np.ndarray | None,
        w_lr: np.ndarray | None,
    ) -> np.ndarray:
        w_all = getattr(km, "_raw_weights_all", km.weights)
        s2 = getattr(km, "_raw_scale_sq", km.scale_sq)
        if not use_lr:
            if gp_alpha is None:
                return np.zeros(len(X_q), dtype=np.float64)
            K_mats = km.component_matrices(X_q, X_ref)
            if k4 is not None and E_ref is not None and E_q is not None:
                K_mats.append(k4(E_q, E_ref))
            K_q = np.zeros((len(X_q), len(X_ref)), dtype=np.float64)
            for wj, Kj in zip(w_all, K_mats):
                K_q += (s2 * wj) * Kj
            return (K_q @ gp_alpha) * r_scale

        if w_lr is None or z_idx is None:
            return np.zeros(len(X_q), dtype=np.float64)
        K_mats = km.component_matrices(X_q, X_ref[z_idx])
        if k4 is not None and E_ref is not None and E_q is not None:
            K_mats.append(k4(E_q, E_ref[z_idx]))
        K_qz = np.zeros((len(X_q), len(z_idx)), dtype=np.float64)
        for wj, Kj in zip(w_all, K_mats):
            K_qz += (s2 * wj) * Kj
        return (K_qz @ w_lr) * r_scale

    def fit(
        self,
        X_T,
        y_T: np.ndarray,
        *,
        groups: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "CrossFittedFuncRefineRegressor":
        y_arr = np.asarray(y_T, dtype=np.float64)
        n = len(y_arr)
        self.splits_ = make_sc_splits(
            n,
            task="regression",
            y=y_arr,
            n_splits=self.n_splits,
            split_type=self.split_type,
            groups=groups,
            timestamps=timestamps,
            seed=self.seed,
        )
        is_df = hasattr(X_T, "iloc")
        self.base_models_ = []
        oof_base = np.zeros(n, dtype=np.float64)
        oof_counts = np.zeros(n, dtype=np.int32)
        oof_emb: np.ndarray | None = None

        for sp in self.splits_:
            X_S = X_T.iloc[sp.support_idx] if is_df else X_T[sp.support_idx]
            X_C = X_T.iloc[sp.calibration_idx] if is_df else X_T[sp.calibration_idx]
            bm = self.base_factory(self.seed + sp.fold_id)
            bm.fit(X_S, y_arr[sp.support_idx])
            self.base_models_.append(bm)
            oof_base[sp.calibration_idx] += np.asarray(bm.predict(X_C), dtype=np.float64)
            oof_counts[sp.calibration_idx] += 1

            if self.use_k4_embeddings and hasattr(bm, "extract_row_embeddings"):
                try:
                    e_c = bm.extract_row_embeddings(X_C)
                    if oof_emb is None:
                        oof_emb = np.zeros((n, e_c.shape[1]), dtype=np.float64)
                    oof_emb[sp.calibration_idx] += e_c
                except Exception:
                    oof_emb = None

        valid_mask = oof_counts > 0
        oof_base[valid_mask] /= oof_counts[valid_mask]
        if oof_emb is not None:
            oof_emb[valid_mask] /= oof_counts[valid_mask, None]
        self.oof_base_ = oof_base

        # Nested OOF evaluation of functional correction on valid OOF rows (strictly out-of-fold!)
        oof_delta = np.zeros(n, dtype=np.float64)
        for sp in self.splits_:
            tr_idx = sp.support_idx[valid_mask[sp.support_idx]]
            va_idx = sp.calibration_idx[valid_mask[sp.calibration_idx]]
            if len(tr_idx) < 8 or len(va_idx) == 0:
                continue
            prep_f = SupportPreprocessor()
            X_tr_raw = X_T.iloc[tr_idx] if is_df else X_T[tr_idx]
            X_va_raw = X_T.iloc[va_idx] if is_df else X_T[va_idx]
            X_tr_p = prep_f.fit_transform(X_tr_raw)
            X_va_p = prep_f.transform(X_va_raw)
            r_tr = y_arr[tr_idx] - oof_base[tr_idx]
            E_tr = oof_emb[tr_idx] if oof_emb is not None else None
            E_va = oof_emb[va_idx] if oof_emb is not None else None
            km_f, k4_f, a_f, rs_f, _, lr_f, z_f, w_f = self._fit_gp_on_residuals(
                X_tr_p, y_arr[tr_idx], r_tr, E_tr, seed=self.seed + 100 + sp.fold_id
            )
            oof_delta[va_idx] = self._eval_gp_delta(km_f, k4_f, X_tr_p, E_tr, X_va_p, E_va, a_f, rs_f, lr_f, z_f, w_f)

        # Select conservative correction strength alpha in [0, 1] strictly on nested-OOF RMSE
        y_eval = y_arr[valid_mask]
        b_eval = oof_base[valid_mask]
        d_eval = oof_delta[valid_mask]
        base_rmse = float(root_mean_squared_error(y_eval, b_eval))
        best_rmse = base_rmse
        best_alpha = 0.0
        for a in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
            err = float(root_mean_squared_error(y_eval, b_eval + a * d_eval))
            if err < best_rmse and err < base_rmse * (1.0 - self.min_rel_improve):
                best_rmse = err
                best_alpha = a
        self.alpha_ = best_alpha

        # Fit final full-OOF discrepancy GP only if alpha > 0
        if best_alpha > 0.0:
            self.prep_ = SupportPreprocessor()
            X_all_raw = X_T.iloc[valid_mask] if is_df else X_T[valid_mask]
            self._X_train_proc = self.prep_.fit_transform(X_all_raw)
            self._E_train = oof_emb[valid_mask] if oof_emb is not None else None
            r_all = y_arr[valid_mask] - oof_base[valid_mask]
            (
                self.kernel_,
                self.k4_kernel_,
                self._gp_alpha,
                self._r_scale,
                _,
                self._use_low_rank,
                self._Z_idx,
                self._woodbury_w,
            ) = self._fit_gp_on_residuals(
                self._X_train_proc, y_arr[valid_mask], r_all, self._E_train, seed=self.seed + 999
            )
            kw = getattr(self.kernel_, "_raw_weights_all", self.kernel_.weights)
        else:
            kw = np.array([])

        if self.refit_full_base:
            ff = self.full_base_factory if self.full_base_factory is not None else self.base_factory
            self.full_base_model_ = ff(self.seed + 777)
            self.full_base_model_.fit(X_T, y_arr)

        self.diagnostics_ = CrossFittedDiagnostics(
            n_folds=len(self.splits_),
            base_oof_loss=base_rmse,
            refined_nested_oof_loss=best_rmse,
            selected_alpha=best_alpha,
            selected_mode="eb_mkl" if best_alpha > 0.0 else "abstain_base",
            kernel_weights=np.asarray(kw, dtype=np.float64),
            effective_dim=float(len(kw)),
            used_k4=(oof_emb is not None),
            abstained=(best_alpha == 0.0),
        )
        return self

    def predict(self, X_Q) -> np.ndarray:
        if self.full_base_model_ is not None:
            m_base = np.asarray(self.full_base_model_.predict(X_Q), dtype=np.float64)
        else:
            base_preds = [np.asarray(bm.predict(X_Q), dtype=np.float64) for bm in self.base_models_]
            m_base = np.mean(base_preds, axis=0)
        if self.alpha_ == 0.0 or self.prep_ is None or self.kernel_ is None or self._X_train_proc is None:
            return m_base

        X_q_p = self.prep_.transform(X_Q)
        E_q = None
        if self.k4_kernel_ is not None and self._E_train is not None:
            try:
                e_parts = [bm.extract_row_embeddings(X_Q) for bm in self.base_models_ if hasattr(bm, "extract_row_embeddings")]
                if e_parts:
                    E_q = np.mean(e_parts, axis=0)
            except Exception:
                E_q = None

        delta = self._eval_gp_delta(
            self.kernel_,
            self.k4_kernel_,
            self._X_train_proc,
            self._E_train,
            X_q_p,
            E_q,
            self._gp_alpha,
            self._r_scale,
            self._use_low_rank,
            self._Z_idx,
            self._woodbury_w,
        )
        out = m_base + self.alpha_ * delta
        return np.where(np.isfinite(out), out, m_base)


class CrossFittedFuncRefineClassifier:
    """Practical K-fold bagged TFM + nested-OOF-validated offset-logit MAP/TempScale refinement."""

    def __init__(
        self,
        base_factory: Callable[[int], BasePredictor],
        *,
        full_base_factory: Callable[[int], BasePredictor] | None = None,
        kernel_keys: Sequence[str] = ("K0", "K1", "K2", "K3"),
        use_k4_embeddings: bool = True,
        use_resid_targeted_kernels: bool = True,
        refit_full_base: bool = True,
        n_splits: int = 5,
        split_type: Literal["iid", "group", "temporal"] = "iid",
        reg_strength: float = 4.0,
        max_exact_n: int = 1536,
        min_rel_improve: float = 0.0005,
        eval_metric: str = "log_loss",
        seed: int = 42,
    ):
        self.base_factory = base_factory
        self.full_base_factory = full_base_factory
        self.kernel_keys = tuple(kernel_keys)
        self.use_k4_embeddings = bool(use_k4_embeddings)
        self.use_resid_targeted_kernels = bool(use_resid_targeted_kernels)
        self.refit_full_base = bool(refit_full_base)
        self.n_splits = int(n_splits)
        self.split_type = split_type
        self.reg_strength = float(reg_strength)
        self.max_exact_n = int(max_exact_n)
        self.min_rel_improve = float(min_rel_improve)
        self.eval_metric = eval_metric
        self.seed = int(seed)

        self.n_classes_: int = 2
        self.base_models_: list[BasePredictor] = []
        self.full_base_model_: BasePredictor | None = None
        self.splits_: list[SupportCalibrationSplit] = []
        self.oof_probs_: np.ndarray | None = None
        self.selected_mode_: str = "abstain_base"
        self.alpha_: float = 0.0
        self.temperature_: float = 1.0
        self.prep_: SupportPreprocessor | None = None
        self.kernel_: KernelMixture | None = None
        self.k4_kernel_: EmbeddingRBFKernel | None = None
        self._X_ref: np.ndarray | None = None
        self._E_ref: np.ndarray | None = None
        self._map_alpha: np.ndarray | None = None
        self.diagnostics_: CrossFittedDiagnostics | None = None

    def _base_proba(self, bm: BasePredictor, X) -> np.ndarray:
        p = np.asarray(bm.predict_proba(X), dtype=np.float64)
        if p.shape[1] != self.n_classes_:
            full = np.full((len(p), self.n_classes_), 1e-6, dtype=np.float64)
            classes = getattr(bm, "classes_", np.arange(p.shape[1]))
            for j, c in enumerate(classes):
                if 0 <= int(c) < self.n_classes_:
                    full[:, int(c)] = p[:, j]
            p = full
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return p / p.sum(axis=1, keepdims=True)

    def _score_loss(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        p = p / p.sum(axis=1, keepdims=True)
        if self.eval_metric == "roc_auc" and self.n_classes_ == 2 and len(np.unique(y_true)) == 2:
            return float(1.0 - roc_auc_score(y_true, p[:, 1]))
        return float(log_loss(y_true, p, labels=list(range(self.n_classes_))))

    def _fit_offset_map(
        self,
        X_tr_p: np.ndarray,
        y_tr: np.ndarray,
        g_base: np.ndarray,
        E_tr: np.ndarray | None,
        seed: int,
    ) -> tuple[KernelMixture, EmbeddingRBFKernel | None, np.ndarray | None, np.ndarray, np.ndarray | None]:
        n = len(y_tr)
        if n > self.max_exact_n:
            rng = np.random.default_rng(seed)
            sub = rng.choice(n, size=self.max_exact_n, replace=False)
            X_sub, y_sub, g_sub = X_tr_p[sub], y_tr[sub], g_base[sub]
            E_sub = E_tr[sub] if E_tr is not None else None
        else:
            X_sub, y_sub, g_sub, E_sub = X_tr_p, y_tr, g_base, E_tr

        n_s = len(y_sub)
        comps = build_default_kernels(task="classification", include=self.kernel_keys, seed=seed)
        km = KernelMixture(comps).fit(X_sub, y_sub)
        # Discrepancy-targeted tree kernel fitted on exact NLL gradient residuals (y - p_base)
        if self.use_resid_targeted_kernels:
            if self.n_classes_ == 2:
                r_grad = y_sub.astype(np.float64) - expit(g_sub)
            else:
                p_sub = softmax(g_sub, axis=1)
                r_grad = 1.0 - p_sub[np.arange(n_s), y_sub]
            k3_res = SupervisedTreeKernel(task="regression", seed=seed + 77, name="K3_resid").fit(X_sub, r_grad)
            km.components.append(k3_res)
            km.n_components = len(km.components)
            km.logits = np.zeros(km.n_components, dtype=np.float64)
        K_mats = km.component_matrices(X_sub)
        k4: EmbeddingRBFKernel | None = None
        if E_sub is not None and E_sub.shape[1] > 0:
            k4 = EmbeddingRBFKernel(length_scale_mult=1.0, name="K4_tfm_emb").fit(E_sub, y_sub)
            K_mats.append(k4(E_sub))

        K_reg = np.mean(K_mats, axis=0)
        K_reg[np.diag_indices(n_s)] += 1e-5
        lam = max(self.reg_strength, 1e-4)

        try:
            if self.n_classes_ == 2:
                def obj_grad(a: np.ndarray) -> tuple[float, np.ndarray]:
                    h = K_reg @ a
                    g = g_sub + h
                    p = expit(g)
                    loss = float(np.sum(np.logaddexp(0.0, g) - y_sub * g) + 0.5 * lam * (a @ h))
                    grad = K_reg @ ((p - y_sub) + lam * a)
                    return loss, grad

                res = minimize(obj_grad, np.zeros(n_s), jac=True, method="L-BFGS-B", options={"maxiter": 80})
                alpha = res.x if np.isfinite(res.x).all() else None
            else:
                C = self.n_classes_
                Y_oh = np.zeros((n_s, C), dtype=np.float64)
                Y_oh[np.arange(n_s), y_sub] = 1.0

                def obj_grad_mc(a_flat: np.ndarray) -> tuple[float, np.ndarray]:
                    A = a_flat.reshape(n_s, C)
                    A = A - np.mean(A, axis=1, keepdims=True)
                    H = K_reg @ A
                    G = g_sub + H
                    lsm = log_softmax(G, axis=1)
                    P = np.exp(lsm)
                    loss = -float(np.sum(Y_oh * lsm)) + 0.5 * lam * float(np.sum(A * H))
                    grad = K_reg @ ((P - Y_oh) + lam * A)
                    grad = grad - np.mean(grad, axis=1, keepdims=True)
                    return loss, grad.ravel()

                res = minimize(obj_grad_mc, np.zeros(n_s * C), jac=True, method="L-BFGS-B", options={"maxiter": 80})
                if np.isfinite(res.x).all():
                    A = res.x.reshape(n_s, C)
                    alpha = A - np.mean(A, axis=1, keepdims=True)
                else:
                    alpha = None
        except Exception:
            alpha = None
        return km, k4, alpha, X_sub, E_sub

    @staticmethod
    def _eval_offset_h(
        km: KernelMixture,
        k4: EmbeddingRBFKernel | None,
        X_ref: np.ndarray,
        E_ref: np.ndarray | None,
        X_q: np.ndarray,
        E_q: np.ndarray | None,
        alpha: np.ndarray | None,
    ) -> np.ndarray:
        if alpha is None:
            return np.zeros((len(X_q),) if alpha is None else (len(X_q), alpha.shape[1]), dtype=np.float64)
        K_mats = km.component_matrices(X_q, X_ref)
        if k4 is not None and E_ref is not None and E_q is not None:
            K_mats.append(k4(E_q, E_ref))
        K_q = np.mean(K_mats, axis=0)
        return K_q @ alpha

    def fit(
        self,
        X_T,
        y_T: np.ndarray,
        *,
        n_classes: int | None = None,
        groups: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "CrossFittedFuncRefineClassifier":
        y_arr = np.asarray(y_T, dtype=int)
        n = len(y_arr)
        self.n_classes_ = int(n_classes) if n_classes is not None else int(np.max(y_arr) + 1)
        task = "binary" if self.n_classes_ == 2 else "multiclass"
        self.splits_ = make_sc_splits(
            n,
            task=task,
            y=y_arr,
            n_splits=self.n_splits,
            split_type=self.split_type,
            groups=groups,
            timestamps=timestamps,
            seed=self.seed,
        )
        is_df = hasattr(X_T, "iloc")
        self.base_models_ = []
        oof_probs = np.zeros((n, self.n_classes_), dtype=np.float64)
        oof_counts = np.zeros(n, dtype=np.int32)
        oof_emb: np.ndarray | None = None

        for sp in self.splits_:
            X_S = X_T.iloc[sp.support_idx] if is_df else X_T[sp.support_idx]
            X_C = X_T.iloc[sp.calibration_idx] if is_df else X_T[sp.calibration_idx]
            bm = self.base_factory(self.seed + sp.fold_id)
            bm.fit(X_S, y_arr[sp.support_idx])
            self.base_models_.append(bm)
            oof_probs[sp.calibration_idx] += self._base_proba(bm, X_C)
            oof_counts[sp.calibration_idx] += 1

            if self.use_k4_embeddings and hasattr(bm, "extract_row_embeddings"):
                try:
                    e_c = bm.extract_row_embeddings(X_C)
                    if oof_emb is None:
                        oof_emb = np.zeros((n, e_c.shape[1]), dtype=np.float64)
                    oof_emb[sp.calibration_idx] += e_c
                except Exception:
                    oof_emb = None

        valid_mask = oof_counts > 0
        oof_probs[valid_mask] /= oof_counts[valid_mask, None]
        if oof_emb is not None:
            oof_emb[valid_mask] /= oof_counts[valid_mask, None]
        self.oof_probs_ = oof_probs
        g_oof = _probs_to_logits(oof_probs)

        # Nested OOF evaluation of offset-logit MAP and temperature scaling
        oof_h = np.zeros_like(g_oof)
        oof_temp_g = np.zeros_like(g_oof)
        for sp in self.splits_:
            tr_idx = sp.support_idx[valid_mask[sp.support_idx]]
            va_idx = sp.calibration_idx[valid_mask[sp.calibration_idx]]
            if len(tr_idx) < 8 or len(va_idx) == 0:
                continue

            # Fold temperature scaling
            g_tr_f, y_tr_f = g_oof[tr_idx], y_arr[tr_idx]
            def _t_loss(lt: np.ndarray) -> float:
                t = float(np.exp(np.clip(lt[0], -2.5, 2.5)))
                sc = g_tr_f / t
                if self.n_classes_ == 2:
                    return float(np.mean(np.logaddexp(0.0, sc) - y_tr_f * sc))
                lsm = log_softmax(sc, axis=1)
                return float(-np.mean(lsm[np.arange(len(y_tr_f)), y_tr_f]))

            res_t = minimize(_t_loss, np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
            t_f = float(np.exp(res_t.x[0])) if res_t.success else 1.0
            oof_temp_g[va_idx] = g_oof[va_idx] / t_f

            # Fold offset-logit MAP
            prep_f = SupportPreprocessor()
            X_tr_raw = X_T.iloc[tr_idx] if is_df else X_T[tr_idx]
            X_va_raw = X_T.iloc[va_idx] if is_df else X_T[va_idx]
            X_tr_p = prep_f.fit_transform(X_tr_raw)
            X_va_p = prep_f.transform(X_va_raw)
            E_tr = oof_emb[tr_idx] if oof_emb is not None else None
            E_va = oof_emb[va_idx] if oof_emb is not None else None
            km_f, k4_f, a_f, X_ref_f, E_ref_f = self._fit_offset_map(
                X_tr_p, y_tr_f, g_tr_f, E_tr, seed=self.seed + 100 + sp.fold_id
            )
            if a_f is not None:
                oof_h[va_idx] = self._eval_offset_h(km_f, k4_f, X_ref_f, E_ref_f, X_va_p, E_va, a_f)

        y_eval = y_arr[valid_mask]
        base_loss = self._score_loss(y_eval, oof_probs[valid_mask])
        best_loss = base_loss
        best_mode = "abstain_base"
        best_alpha = 0.0

        # Check temperature scaling
        temp_loss = self._score_loss(y_eval, _logits_to_probs(oof_temp_g[valid_mask], self.n_classes_))
        if temp_loss < best_loss and temp_loss < base_loss * (1.0 - self.min_rel_improve):
            best_loss = temp_loss
            best_mode = "temp_scale"

        # Check offset-logit MAP strengths
        for a in (0.05, 0.15, 0.3, 0.5, 0.75, 1.0):
            cand_p = _logits_to_probs(g_oof[valid_mask] + a * oof_h[valid_mask], self.n_classes_)
            err = self._score_loss(y_eval, cand_p)
            if err < best_loss and err < base_loss * (1.0 - self.min_rel_improve):
                best_loss = err
                best_mode = "offset_map"
                best_alpha = a

        self.selected_mode_ = best_mode
        self.alpha_ = best_alpha

        if best_mode == "temp_scale":
            g_v, y_v = g_oof[valid_mask], y_arr[valid_mask]
            def _t_loss_all(lt: np.ndarray) -> float:
                t = float(np.exp(np.clip(lt[0], -2.5, 2.5)))
                sc = g_v / t
                if self.n_classes_ == 2:
                    return float(np.mean(np.logaddexp(0.0, sc) - y_v * sc))
                lsm = log_softmax(sc, axis=1)
                return float(-np.mean(lsm[np.arange(len(y_v)), y_v]))

            res_t = minimize(_t_loss_all, np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
            self.temperature_ = float(np.exp(res_t.x[0])) if res_t.success else 1.0
        elif best_mode == "offset_map":
            self.prep_ = SupportPreprocessor()
            X_all_raw = X_T.iloc[valid_mask] if is_df else X_T[valid_mask]
            X_all_p = self.prep_.fit_transform(X_all_raw)
            E_all = oof_emb[valid_mask] if oof_emb is not None else None
            self.kernel_, self.k4_kernel_, self._map_alpha, self._X_ref, self._E_ref = self._fit_offset_map(
                X_all_p, y_arr[valid_mask], g_oof[valid_mask], E_all, seed=self.seed + 999
            )

        if self.refit_full_base:
            ff = self.full_base_factory if self.full_base_factory is not None else self.base_factory
            self.full_base_model_ = ff(self.seed + 777)
            self.full_base_model_.fit(X_T, y_arr)

        self.diagnostics_ = CrossFittedDiagnostics(
            n_folds=len(self.splits_),
            base_oof_loss=base_loss,
            refined_nested_oof_loss=best_loss,
            selected_alpha=best_alpha,
            selected_mode=best_mode,
            kernel_weights=np.array([]),
            effective_dim=0.0,
            used_k4=(oof_emb is not None),
            abstained=(best_mode == "abstain_base"),
        )
        return self

    def predict_proba(self, X_Q) -> np.ndarray:
        if self.full_base_model_ is not None:
            p_bag = self._base_proba(self.full_base_model_, X_Q)
        else:
            p_bag = np.mean([self._base_proba(bm, X_Q) for bm in self.base_models_], axis=0)
        p_bag = np.clip(p_bag, 1e-6, 1.0 - 1e-6)
        p_bag = p_bag / p_bag.sum(axis=1, keepdims=True)

        if self.selected_mode_ == "abstain_base":
            return p_bag

        g_bag = _probs_to_logits(p_bag)
        if self.selected_mode_ == "temp_scale":
            return _logits_to_probs(g_bag / self.temperature_, self.n_classes_)

        if self._map_alpha is None or self.prep_ is None or self.kernel_ is None or self._X_ref is None:
            return p_bag

        X_q_p = self.prep_.transform(X_Q)
        E_q = None
        if self.k4_kernel_ is not None and self._E_ref is not None:
            try:
                e_parts = [bm.extract_row_embeddings(X_Q) for bm in self.base_models_ if hasattr(bm, "extract_row_embeddings")]
                if e_parts:
                    E_q = np.mean(e_parts, axis=0)
            except Exception:
                E_q = None
        h_q = self._eval_offset_h(self.kernel_, self.k4_kernel_, self._X_ref, self._E_ref, X_q_p, E_q, self._map_alpha)
        p_out = _logits_to_probs(g_bag + self.alpha_ * h_q, self.n_classes_)
        return np.where(np.isfinite(p_out), p_out, p_bag)
