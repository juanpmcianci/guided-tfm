"""PSD functional covariance components (K0, K1, K3) and adaptive kernel mixtures.

Every kernel component is fitted strictly on support set S (never C or Q), normalized by its
mean support diagonal (so mixture weights are scale-comparable), and guaranteed positive
semidefinite on any joint set of points.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import lightgbm as lgb
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax


class KernelComponent(ABC):
    """Base interface for a normalized PSD kernel component k_j(x, x')."""

    name: str = "base"

    def __init__(self, name: str):
        self.name = name
        self._diag_scale: float = 1.0
        self._fitted: bool = False

    def fit(self, X_S: np.ndarray, y_S: np.ndarray | None = None) -> "KernelComponent":
        self._fit_impl(X_S, y_S)
        diag = self._raw_diag(X_S)
        mean_diag = float(np.mean(diag)) if len(diag) > 0 else 1.0
        self._diag_scale = mean_diag if mean_diag > 1e-12 else 1.0
        self._fitted = True
        return self

    def __call__(self, X1: np.ndarray, X2: np.ndarray | None = None) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Kernel {self.name} must be fitted on S before evaluation.")
        K = self._raw_kernel(X1, X1 if X2 is None else X2)
        if X2 is None:
            K = 0.5 * (K + K.T)
        return K / self._diag_scale

    def diag(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Kernel {self.name} must be fitted on S before diag().")
        return self._raw_diag(X) / self._diag_scale

    @abstractmethod
    def _fit_impl(self, X_S: np.ndarray, y_S: np.ndarray | None) -> None:
        ...

    @abstractmethod
    def _raw_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        ...

    def _raw_diag(self, X: np.ndarray) -> np.ndarray:
        return np.diag(self._raw_kernel(X, X)).copy()


class LinearKernel(KernelComponent):
    """K0: Constant intercept + scaled linear kernel k(x, x') = c + (x . x') / d."""

    def __init__(self, intercept: float = 1.0, name: str = "K0_linear"):
        super().__init__(name=name)
        self.intercept = float(intercept)
        self._d: int = 1

    def _fit_impl(self, X_S: np.ndarray, y_S: np.ndarray | None) -> None:
        self._d = max(1, int(X_S.shape[1]))

    def _raw_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        return self.intercept + (X1 @ X2.T) / float(self._d)

    def _raw_diag(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + np.sum(X * X, axis=1) / float(self._d)


class SmoothRBFMaternKernel(KernelComponent):
    """K1: Multi-scale smooth RBF or Matérn-3/2 kernel on support-scaled features.

    Length scale base is calibrated via the median pairwise Euclidean distance on a support
    subsample (strictly S-only), multiplied by ``length_scale_mult``.
    """

    def __init__(
        self,
        family: str = "matern32",
        length_scale_mult: float = 1.0,
        name: str | None = None,
    ):
        super().__init__(name=name or f"K1_{family}_ls{length_scale_mult:g}")
        if family not in ("rbf", "matern32"):
            raise ValueError(f"Unsupported smooth kernel family: {family}")
        self.family = family
        self.length_scale_mult = float(length_scale_mult)
        self._length_scale: float = 1.0

    def _fit_impl(self, X_S: np.ndarray, y_S: np.ndarray | None) -> None:
        n = len(X_S)
        if n <= 1:
            self._length_scale = 1.0
            return
        rng = np.random.default_rng(0)
        sub = X_S if n <= 512 else X_S[rng.choice(n, size=512, replace=False)]
        dists = cdist(sub, sub, metric="euclidean")
        tri = dists[np.triu_indices(len(sub), k=1)]
        pos = tri[tri > 1e-12]
        med = float(np.median(pos)) if len(pos) > 0 else float(np.sqrt(max(1, X_S.shape[1])))
        self._length_scale = max(1e-3, med * self.length_scale_mult)

    def _raw_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        d = cdist(X1, X2, metric="euclidean") / self._length_scale
        if self.family == "rbf":
            return np.exp(-0.5 * (d * d))
        s3 = np.sqrt(3.0) * d
        return (1.0 + s3) * np.exp(-s3)

    def _raw_diag(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X), dtype=np.float64)


class SupervisedTreeKernel(KernelComponent):
    """K3: Support-trained LightGBM gain-weighted leaf co-occurrence kernel.

    k_tree(x, x') = sum_t w_t * 1[leaf_t(x) == leaf_t(x')],  w_t >= 0, sum_t w_t = 1.
    Guaranteed PSD because each tree induces an explicit one-hot leaf indicator feature map.
    """

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 100,
        num_leaves: int = 15,
        learning_rate: float = 0.05,
        gain_power: float = 0.5,
        seed: int = 42,
        name: str = "K3_tree",
    ):
        super().__init__(name=name)
        self.task = task
        self.n_estimators = int(n_estimators)
        self.num_leaves = int(num_leaves)
        self.learning_rate = float(learning_rate)
        self.gain_power = float(gain_power)
        self.seed = int(seed)
        self._model = None
        self._tree_weights: np.ndarray | None = None

    def _fit_impl(self, X_S: np.ndarray, y_S: np.ndarray | None) -> None:
        if y_S is None:
            raise ValueError("SupervisedTreeKernel requires support targets y_S.")
        n_s = len(X_S)
        params = dict(
            n_estimators=min(self.n_estimators, max(10, n_s)),
            num_leaves=min(self.num_leaves, max(4, n_s // 4)),
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=max(2, min(20, n_s // 10)),
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        if self.task == "regression":
            self._model = lgb.LGBMRegressor(**params).fit(X_S, np.asarray(y_S, dtype=np.float64))
        else:
            self._model = lgb.LGBMClassifier(**params).fit(X_S, np.asarray(y_S, dtype=int))

        leaves_s = self._model.predict(X_S[: min(2, n_s)], pred_leaf=True)
        n_trees = leaves_s.shape[1]
        # Extract per-tree total split gain; fall back to uniform if unavailable
        try:
            dump = self._model.booster_.dump_model()
            gains = []
            for t in dump.get("tree_info", []):
                gains.append(_sum_tree_gain(t.get("tree_structure", {})))
            g = np.asarray(gains[:n_trees], dtype=np.float64)
            if len(g) < n_trees:
                g = np.pad(g, (0, n_trees - len(g)), constant_values=1.0)
            g = np.maximum(g, 0.0) ** self.gain_power
            total = float(g.sum())
            self._tree_weights = g / total if total > 1e-12 else np.full(n_trees, 1.0 / n_trees)
        except Exception:
            self._tree_weights = np.full(n_trees, 1.0 / n_trees, dtype=np.float64)

    def _raw_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        assert self._model is not None and self._tree_weights is not None
        L1 = np.asarray(self._model.predict(X1, pred_leaf=True), dtype=np.int32)
        L2 = np.asarray(self._model.predict(X2, pred_leaf=True), dtype=np.int32)
        n1, n2 = L1.shape[0], L2.shape[0]
        K = np.zeros((n1, n2), dtype=np.float64)
        # Vectorized per-tree accumulation (memory-light, exact PSD)
        for t, w in enumerate(self._tree_weights):
            if w <= 0.0:
                continue
            K += w * (L1[:, t : t + 1] == L2[None, :, t])
        return K

    def _raw_diag(self, X: np.ndarray) -> np.ndarray:
        assert self._tree_weights is not None
        return np.full(len(X), float(np.sum(self._tree_weights)), dtype=np.float64)


def _sum_tree_gain(node: dict) -> float:
    if not isinstance(node, dict):
        return 0.0
    total = float(node.get("split_gain", 0.0))
    if "left_child" in node:
        total += _sum_tree_gain(node["left_child"])
    if "right_child" in node:
        total += _sum_tree_gain(node["right_child"])
    return total


class KernelMixture:
    """Weighted PSD mixture K_theta = scale^2 * sum_j softmax(logits)_j * K_j."""

    def __init__(self, components: Sequence[KernelComponent]):
        if not components:
            raise ValueError("KernelMixture requires at least one KernelComponent.")
        self.components = list(components)
        self.n_components = len(self.components)
        self.logits = np.zeros(self.n_components, dtype=np.float64)
        self.log_scale = 0.0
        self._fitted = False

    @property
    def weights(self) -> np.ndarray:
        return softmax(self.logits)

    @property
    def scale_sq(self) -> float:
        return float(np.exp(2.0 * self.log_scale))

    def set_params(self, logits: np.ndarray, log_scale: float) -> None:
        self.logits = np.asarray(logits, dtype=np.float64).copy()
        self.log_scale = float(log_scale)

    def fit(self, X_S: np.ndarray, y_S: np.ndarray | None = None) -> "KernelMixture":
        for comp in self.components:
            comp.fit(X_S, y_S)
        self._fitted = True
        return self

    def component_matrices(
        self, X1: np.ndarray, X2: np.ndarray | None = None
    ) -> list[np.ndarray]:
        return [comp(X1, X2) for comp in self.components]

    def combine(
        self,
        matrices: Sequence[np.ndarray],
        logits: np.ndarray | None = None,
        log_scale: float | None = None,
    ) -> np.ndarray:
        w = softmax(self.logits if logits is None else logits)
        s2 = float(np.exp(2.0 * (self.log_scale if log_scale is None else log_scale)))
        out = np.zeros_like(matrices[0], dtype=np.float64)
        for wj, Kj in zip(w, matrices):
            out += (s2 * wj) * Kj
        return out

    def __call__(self, X1: np.ndarray, X2: np.ndarray | None = None) -> np.ndarray:
        mats = self.component_matrices(X1, X2)
        K = self.combine(mats)
        if X2 is None:
            K = 0.5 * (K + K.T)
        return K

    def diag(self, X: np.ndarray) -> np.ndarray:
        w = self.weights
        s2 = self.scale_sq
        out = np.zeros(len(X), dtype=np.float64)
        for wj, comp in zip(w, self.components):
            out += (s2 * wj) * comp.diag(X)
        return out


class SparseAdditiveKernel(KernelComponent):
    """K2: Support-weighted sparse additive Matérn-3/2 kernel sum_j w_j k_j(x_j, x'_j).

    Relevance weights w_j >= 0 (sum w_j = 1) are estimated strictly on S via marginal target
    dependence (squared Pearson correlation with y_S, or ANOVA F-score proxy for multiclass),
    automatically suppressing nuisance dimensions in high-d sparse regimes.
    """

    def __init__(self, top_k: int = 32, length_scale_mult: float = 1.0, name: str = "K2_additive"):
        super().__init__(name=name)
        self.top_k = int(top_k)
        self.length_scale_mult = float(length_scale_mult)
        self._active_idx: np.ndarray = np.array([0], dtype=int)
        self._weights: np.ndarray = np.array([1.0], dtype=np.float64)
        self._scales: np.ndarray = np.array([1.0], dtype=np.float64)

    def _fit_impl(self, X_S: np.ndarray, y_S: np.ndarray | None) -> None:
        d = X_S.shape[1]
        if d == 0:
            self._active_idx = np.array([], dtype=int)
            self._weights = np.array([], dtype=np.float64)
            self._scales = np.array([], dtype=np.float64)
            return

        if y_S is None or len(y_S) < 4:
            scores = np.ones(d, dtype=np.float64)
        else:
            y_arr = np.asarray(y_S, dtype=np.float64)
            y_c = y_arr - np.mean(y_arr)
            y_norm = float(np.linalg.norm(y_c))
            X_c = X_S - np.mean(X_S, axis=0, keepdims=True)
            x_norms = np.linalg.norm(X_c, axis=0)
            valid = (x_norms > 1e-12) & (y_norm > 1e-12)
            scores = np.zeros(d, dtype=np.float64)
            if np.any(valid):
                corr = (X_c[:, valid].T @ y_c) / (x_norms[valid] * y_norm)
                scores[valid] = np.maximum(corr ** 2, 1e-4)
            else:
                scores[:] = 1.0

        k = min(d, self.top_k)
        top_idx = np.argsort(-scores)[:k]
        w = scores[top_idx]
        w_sum = float(np.sum(w))
        self._active_idx = top_idx.astype(int)
        self._weights = w / w_sum if w_sum > 1e-12 else np.full(k, 1.0 / k)

        scales = np.std(X_S[:, self._active_idx], axis=0)
        self._scales = np.where(scales > 1e-3, scales, 1.0) * self.length_scale_mult

    def _raw_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        n1, n2 = len(X1), len(X2)
        if len(self._active_idx) == 0:
            return np.ones((n1, n2), dtype=np.float64)
        K = np.zeros((n1, n2), dtype=np.float64)
        for j_pos, col in enumerate(self._active_idx):
            w = self._weights[j_pos]
            if w <= 0.0:
                continue
            s3 = np.sqrt(3.0) * np.abs(X1[:, col : col + 1] - X2[None, :, col]) / self._scales[j_pos]
            K += w * (1.0 + s3) * np.exp(-s3)
        return K

    def _raw_diag(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X), dtype=np.float64)


class EmbeddingRBFKernel(KernelComponent):
    """K4: Query-batch-invariant RBF/cosine kernel on frozen TFM row embeddings phi_S(x).

    Expects pre-extracted or callable embeddings ``embed_fn(X_raw) -> (n, d_emb)``.
    When operating on already-embedded arrays, uses L2-normalized features with RBF kernel
    (strictly PSD, bounded in (0, 1]).
    """

    def __init__(self, length_scale_mult: float = 1.0, name: str = "K4_tfm_emb"):
        super().__init__(name=name)
        self.length_scale_mult = float(length_scale_mult)
        self._length_scale: float = 1.0

    @staticmethod
    def _l2_norm(E: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        return E / np.where(norms > 1e-12, norms, 1.0)

    def _fit_impl(self, X_S: np.ndarray, y_S: np.ndarray | None) -> None:
        E = self._l2_norm(X_S)
        n = len(E)
        if n <= 1:
            self._length_scale = 1.0
            return
        rng = np.random.default_rng(0)
        sub = E if n <= 512 else E[rng.choice(n, size=512, replace=False)]
        dists = cdist(sub, sub, metric="euclidean")
        tri = dists[np.triu_indices(len(sub), k=1)]
        pos = tri[tri > 1e-12]
        med = float(np.median(pos)) if len(pos) > 0 else 1.0
        self._length_scale = max(1e-3, med * self.length_scale_mult)

    def _raw_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        E1 = self._l2_norm(X1)
        E2 = self._l2_norm(X2)
        d = cdist(E1, E2, metric="euclidean") / self._length_scale
        return np.exp(-0.5 * (d * d))

    def _raw_diag(self, X: np.ndarray) -> np.ndarray:
        return np.ones(len(X), dtype=np.float64)


def build_default_kernels(
    task: str = "regression",
    include: Sequence[str] = ("K0", "K1", "K2", "K3"),
    seed: int = 42,
) -> list[KernelComponent]:
    """Build standard K0 (linear), K1 (multi-scale smooth), K2 (sparse additive), K3 (tree) bank."""
    comps: list[KernelComponent] = []
    for key in include:
        if key == "K0":
            comps.append(LinearKernel(intercept=1.0, name="K0_linear"))
        elif key == "K1":
            comps.append(SmoothRBFMaternKernel(family="matern32", length_scale_mult=0.5, name="K1_matern_s"))
            comps.append(SmoothRBFMaternKernel(family="matern32", length_scale_mult=1.0, name="K1_matern_m"))
            comps.append(SmoothRBFMaternKernel(family="rbf", length_scale_mult=2.0, name="K1_rbf_l"))
        elif key == "K2":
            comps.append(SparseAdditiveKernel(top_k=32, length_scale_mult=1.0, name="K2_additive"))
        elif key == "K3":
            comps.append(SupervisedTreeKernel(task=task, seed=seed, name="K3_tree"))
        else:
            raise ValueError(f"Unknown kernel key: {key}")
    return comps
