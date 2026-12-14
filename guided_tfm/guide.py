"""LightGBM global guide: OOF predictions, gain-weighted leaf proximity, gated Shannon pruning, and deferral uncertainty."""

import numpy as np
from scipy.special import expit, softmax
from sklearn.model_selection import KFold, StratifiedKFold
import lightgbm as lgb


def _sum_tree_gain(node: dict) -> float:
    if "split_gain" not in node:
        return 0.0
    g = float(node.get("split_gain", 0.0))
    if "left_child" in node:
        g += _sum_tree_gain(node["left_child"])
    if "right_child" in node:
        g += _sum_tree_gain(node["right_child"])
    return g


def extract_tree_gain_weights(lgb_model, power: float = 0.5) -> np.ndarray:
    """Compute normalized tree weights proportional to (total split gain)^power."""
    dump = lgb_model.booster_.dump_model()
    gains = np.array(
        [_sum_tree_gain(t["tree_structure"]) for t in dump["tree_info"]],
        dtype=np.float64,
    )
    gains = np.maximum(gains, 1e-12)
    w = gains**power
    w /= w.sum()
    return w.astype(np.float32)


def shannon_gain_feature_mask(
    lgb_model,
    n_train: int,
    d: int,
    context_size: int,
    mult: float = 1.5,
    d_prune_threshold: int = 50,
    prune_when_n_exceeds_ctx: bool = True,
) -> tuple[np.ndarray, float, bool]:
    """Gate Shannon gain-entropy pruning based on backbone capacity."""
    gains = lgb_model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    total = gains.sum()
    if total <= 0:
        return np.ones(d, dtype=bool), float(d), False
    p = gains / total
    p_pos = p[p > 0]
    H = float(-np.sum(p_pos * np.log(p_pos)))
    d_eff = float(np.exp(H))

    # Gate: only prune when feature dilution or context limits apply
    if d <= d_prune_threshold and (not prune_when_n_exceeds_ctx or n_train <= context_size):
        return np.ones(d, dtype=bool), d_eff, False

    k_keep = min(d, max(2, int(np.ceil(mult * d_eff))))
    top_idx = np.argsort(-gains)[:k_keep]
    mask = np.zeros(d, dtype=bool)
    mask[top_idx] = True
    return mask, d_eff, bool(k_keep < d)


def fit_lgbm_oof(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    task: str = "regression",
    n_classes: int = 1,
    context_size: int = 800,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """Fit 5-fold OOF LightGBM + full guide model and extract leaves, weights, and deferral scores."""
    n_train, n_test = len(X_train), len(X_test)
    n_est = 100 if n_train < 1000 else 200
    params = dict(
        n_estimators=n_est,
        learning_rate=0.05,
        num_leaves=15 if n_train < 1000 else 31,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )

    if task == "regression":
        oof_F = np.zeros(n_train, dtype=np.float64)
        test_F = np.zeros(n_test, dtype=np.float64)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr_idx, va_idx in kf.split(X_train):
            m = lgb.LGBMRegressor(**params)
            m.fit(X_train[tr_idx], y_train[tr_idx])
            oof_F[va_idx] = m.predict(X_train[va_idx])
            test_F += m.predict(X_test) / n_splits
        full_model = lgb.LGBMRegressor(**params).fit(X_train, y_train)
        oof_prob, test_prob = oof_F, test_F

        # Learned residual-magnitude predictor for regression H3 deferral
        abs_res = np.abs(y_train - oof_F)
        err_model = lgb.LGBMRegressor(
            n_estimators=50,
            learning_rate=0.05,
            num_leaves=15,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        ).fit(X_train, abs_res)
        uncertainty = np.maximum(err_model.predict(X_test), 0.0)
    else:
        if n_classes == 2:
            oof_F = np.zeros(n_train, dtype=np.float64)
            test_F = np.zeros(n_test, dtype=np.float64)
        else:
            oof_F = np.zeros((n_train, n_classes), dtype=np.float64)
            test_F = np.zeros((n_test, n_classes), dtype=np.float64)
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr_idx, va_idx in kf.split(X_train, y_train):
            m = lgb.LGBMClassifier(**params)
            m.fit(X_train[tr_idx], y_train[tr_idx])
            oof_F[va_idx] = m.predict(X_train[va_idx], raw_score=True)
            test_F += m.predict(X_test, raw_score=True) / n_splits
        full_model = lgb.LGBMClassifier(**params).fit(X_train, y_train)
        if n_classes == 2:
            oof_prob = expit(oof_F)
            test_prob = expit(test_F)
            p_clip = np.clip(test_prob, 1e-6, 1 - 1e-6)
            uncertainty = -(p_clip * np.log(p_clip) + (1 - p_clip) * np.log(1 - p_clip))
        else:
            oof_prob = softmax(oof_F, axis=1)
            test_prob = softmax(test_F, axis=1)
            p_clip = np.clip(test_prob, 1e-6, 1 - 1e-6)
            uncertainty = -np.sum(p_clip * np.log(p_clip), axis=1)

    train_leaves = full_model.predict(X_train, pred_leaf=True)
    test_leaves = full_model.predict(X_test, pred_leaf=True)
    tree_weights = extract_tree_gain_weights(full_model, power=0.5)
    feat_mask, d_eff, pruning_active = shannon_gain_feature_mask(
        full_model, n_train, X_train.shape[1], context_size=context_size, mult=1.5
    )

    return {
        "oof_F": oof_F,
        "test_F": test_F,
        "oof_prob": oof_prob,
        "test_prob": test_prob,
        "train_leaves": train_leaves,
        "test_leaves": test_leaves,
        "tree_weights": tree_weights,
        "feat_mask": feat_mask,
        "d_eff": d_eff,
        "pruning_active": pruning_active,
        "uncertainty": uncertainty,
    }


def compute_weighted_leaf_proximity(
    query_leaves: np.ndarray,
    ref_leaves: np.ndarray,
    tree_weights: np.ndarray,
    max_trees: int = 250,
) -> np.ndarray:
    """Compute gain-weighted leaf co-occurrence proximity matrix (n_q, n_ref)."""
    n_q, n_trees = query_leaves.shape
    n_ref = ref_leaves.shape[0]
    prox = np.zeros((n_q, n_ref), dtype=np.float32)
    if n_trees > max_trees:
        top_t = np.argpartition(tree_weights, -max_trees)[-max_trees:]
        w_sub = tree_weights[top_t]
        w_sub = w_sub / w_sub.sum()
        for idx, t in enumerate(top_t):
            prox += w_sub[idx] * (query_leaves[:, t : t + 1] == ref_leaves[None, :, t])
    else:
        for t in range(n_trees):
            prox += tree_weights[t] * (query_leaves[:, t : t + 1] == ref_leaves[None, :, t])
    return prox
