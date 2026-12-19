"""Synthetic hierarchical grouped-shift & matched IID episode generators for meta-fine-tuning.

Generates realistic tabular episodes of the form:
    y_{ig} = f(x_{ig}^{inv}) + b_g + h_g(x_{ig}) + eps_{ig}
with:
  - Shared nonlinear invariant mechanism f (MLP / interaction / piecewise-tree)
  - Group-specific offsets b_g and group-specific slopes h_g
  - Group-proxy spurious features x_{ig}^{spu} = A z_g + eta_{ig} that tempt IID models
    to memorize group-specific offsets instead of invariant relationships
  - Strictly disjoint context groups and query groups (G_ctx ∩ G_qry = ∅)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Episode:
    X_ctx: pd.DataFrame
    y_ctx: np.ndarray
    X_qry: pd.DataFrame
    y_qry: np.ndarray
    task: str  # "classification" or "regression"
    n_classes: int
    regime: str  # "grouped" or "iid"
    groups_ctx: np.ndarray
    groups_qry: np.ndarray


def _random_nonlinear_f(X: np.ndarray, out_dim: int, rng: np.random.Generator) -> np.ndarray:
    """Random nonlinear tabular function (mix of MLP, quadratic interactions, and thresholded trees)."""
    n, d = X.shape
    h = int(rng.integers(12, 32))
    W1 = rng.normal(0.0, 1.0 / np.sqrt(max(1, d)), size=(d, h))
    b1 = rng.normal(0.0, 0.5, size=(h,))
    act_choice = int(rng.integers(0, 3))
    Z = X @ W1 + b1
    if act_choice == 0:
        H = np.tanh(Z)
    elif act_choice == 1:
        H = np.maximum(0.0, Z) - 0.1 * np.maximum(0.0, -Z)  # leaky relu
    else:
        # Smooth tree-like step + interaction
        H = np.tanh(2.5 * Z) * np.cos(0.7 * Z)
    W2 = rng.normal(0.0, 1.0 / np.sqrt(h), size=(h, out_dim))
    out = H @ W2

    # Add sparse pairwise multiplicative interaction (common in tabular data)
    if d >= 2:
        n_int = min(4, d // 2)
        for _ in range(n_int):
            i, j = rng.choice(d, size=2, replace=False)
            w_ij = rng.normal(0.0, 0.35, size=(1, out_dim))
            out = out + (X[:, i : i + 1] * X[:, j : j + 1]) @ w_ij
    return out


def sample_grouped_episode(
    *,
    task: str = "classification",
    seed: int = 0,
    n_groups_ctx: int | None = None,
    n_groups_qry: int | None = None,
    rows_per_group: int | None = None,
    split_mode: str = "grouped",  # "grouped" (disjoint groups) or "iid" (random split on same table)
    shift_strength: float = 1.0,
) -> Episode:
    """Sample one hierarchical grouped tabular episode (classification or regression)."""
    rng = np.random.default_rng(seed)

    g_ctx = int(n_groups_ctx if n_groups_ctx is not None else rng.integers(8, 22))
    g_qry = int(n_groups_qry if n_groups_qry is not None else rng.integers(3, 8))
    g_tot = g_ctx + g_qry
    rpg = int(rows_per_group if rows_per_group is not None else rng.integers(14, 36))
    n_tot = g_tot * rpg

    d_inv = int(rng.integers(4, 14))
    d_spu = int(rng.integers(2, 10))
    d_noise = int(rng.integers(2, 8))
    k_lat = int(rng.integers(2, 6))

    n_classes = 1 if task == "regression" else int(rng.choice([2, 2, 2, 3, 4]))
    out_dim = 1 if task == "regression" else n_classes

    # Group latent factors z_g ~ N(0, I)
    z_g = rng.normal(0.0, 1.0, size=(g_tot, k_lat))
    group_ids = np.repeat(np.arange(g_tot), rpg)

    # 1. Invariant features: mild group-level covariate shift + within-group variation
    A_inv = rng.normal(0.0, 0.35 * shift_strength / np.sqrt(k_lat), size=(k_lat, d_inv))
    X_inv = z_g[group_ids] @ A_inv + rng.normal(0.0, 1.0, size=(n_tot, d_inv))

    # 2. Group-proxy spurious features: strongly reflect group identity z_g
    A_spu = rng.normal(0.0, 1.4 / np.sqrt(k_lat), size=(k_lat, d_spu))
    X_spu = z_g[group_ids] @ A_spu + rng.normal(0.0, 0.25, size=(n_tot, d_spu))

    # 3. Pure noise features
    X_noise = rng.normal(0.0, 1.0, size=(n_tot, d_noise))

    # Shared invariant signal f(X_inv)
    f_sig = _random_nonlinear_f(X_inv, out_dim=out_dim, rng=rng)
    f_sig = (f_sig - f_sig.mean(axis=0, keepdims=True)) / (f_sig.std(axis=0, keepdims=True) + 1e-6)

    # Group-specific offset b_g (predictable from X_spu inside seen groups, ZERO transfer to unseen groups!)
    W_bg = rng.normal(0.0, 0.85 * shift_strength / np.sqrt(k_lat), size=(k_lat, out_dim))
    b_g = (z_g @ W_bg)[group_ids]

    # Group-specific interaction h_g(X_inv) (group-dependent slope perturbation)
    d_h = min(4, d_inv)
    W_hg = rng.normal(0.0, 0.45 * shift_strength / np.sqrt(k_lat * d_h), size=(k_lat, d_h, out_dim))
    # For each row i of group g: sum_j (z_g @ W_hg[:, j, :]) * X_inv[i, j]
    slopes_g = np.einsum("gk,kjo->gjo", z_g, W_hg)
    h_sig = np.einsum("ij,ijo->io", X_inv[:, :d_h], slopes_g[group_ids])

    noise_std = float(rng.uniform(0.15, 0.45))
    logits = f_sig + b_g + h_sig + rng.normal(0.0, noise_std, size=(n_tot, out_dim))

    if task == "regression":
        y_all = logits[:, 0].astype(np.float32)
        y_all = (y_all - y_all.mean()) / (y_all.std() + 1e-6)
    else:
        if n_classes == 2:
            # Binary logits with mild random class imbalance
            bias = float(rng.uniform(-0.8, 0.8))
            p1 = 1.0 / (1.0 + np.exp(-1.6 * (logits[:, 1] - logits[:, 0] + bias)))
            y_all = (rng.uniform(0.0, 1.0, size=n_tot) < p1).astype(int)
        else:
            z = 1.8 * logits
            z = z - z.max(axis=1, keepdims=True)
            probs = np.exp(z)
            probs = probs / probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.uniform(0.0, 1.0, size=(n_tot, 1))
            y_all = np.argmax(u < cdf, axis=1).astype(int)
        # Ensure all classes exist in context
        if len(np.unique(y_all)) < n_classes:
            return sample_grouped_episode(
                task=task,
                seed=seed + 99991,
                n_groups_ctx=n_groups_ctx,
                n_groups_qry=n_groups_qry,
                rows_per_group=rows_per_group,
                split_mode=split_mode,
                shift_strength=shift_strength,
            )

    # Concatenate and randomly permute columns so Kumo cannot rely on column order
    X_all = np.hstack([X_inv, X_spu, X_noise]).astype(np.float32)
    col_perm = rng.permutation(X_all.shape[1])
    X_all = X_all[:, col_perm]
    cols = [f"f{j}" for j in range(X_all.shape[1])]
    df_all = pd.DataFrame(X_all, columns=cols)

    # Split into context and query
    n_ctx_target = g_ctx * rpg
    if split_mode == "grouped":
        g_perm = rng.permutation(g_tot)
        ctx_groups = set(g_perm[:g_ctx].tolist())
        is_ctx = np.array([g in ctx_groups for g in group_ids], dtype=bool)
        ctx_idx = np.where(is_ctx)[0]
        qry_idx = np.where(~is_ctx)[0]
    else:
        perm = rng.permutation(n_tot)
        ctx_idx = perm[:n_ctx_target]
        qry_idx = perm[n_ctx_target:]

    # Ensure classification context contains all classes present in query
    if task == "classification" and not set(np.unique(y_all[qry_idx])).issubset(set(np.unique(y_all[ctx_idx]))):
        return sample_grouped_episode(
            task=task,
            seed=seed + 77773,
            n_groups_ctx=n_groups_ctx,
            n_groups_qry=n_groups_qry,
            rows_per_group=rows_per_group,
            split_mode=split_mode,
            shift_strength=shift_strength,
        )

    return Episode(
        X_ctx=df_all.iloc[ctx_idx].reset_index(drop=True),
        y_ctx=y_all[ctx_idx],
        X_qry=df_all.iloc[qry_idx].reset_index(drop=True),
        y_qry=y_all[qry_idx],
        task=task,
        n_classes=n_classes,
        regime=split_mode,
        groups_ctx=group_ids[ctx_idx],
        groups_qry=group_ids[qry_idx],
    )
