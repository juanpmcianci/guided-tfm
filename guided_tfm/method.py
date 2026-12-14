"""Guided-TFM, Stacking, PFN-Boost, and wall-clock Pareto deferral evaluation."""

import time
import numpy as np
from scipy.special import expit, logit, softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit
import lightgbm as lgb

from .backbones import make_tfm_model, sync_device
from .guide import compute_weighted_leaf_proximity


def _apply_mask(X: np.ndarray, feat_mask: np.ndarray | None) -> np.ndarray:
    if feat_mask is not None and feat_mask.sum() >= 2:
        return X[:, feat_mask]
    return X


def batched_local_reg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_q: np.ndarray,
    sim_matrix: np.ndarray,
    backbone: str,
    device: str,
    context_size: int = 800,
    n_batches: int = 10,
    n_estimators: int = 2,
    feat_mask: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Run local leaf-proximity-retrieved TFM regression in clustered query batches."""
    X_tr_u = _apply_mask(X_tr, feat_mask)
    X_q_u = _apply_mask(X_q, feat_mask)
    n_tr, n_q = len(X_tr_u), len(X_q_u)
    if n_q == 0:
        return np.zeros(0, dtype=np.float64)

    if n_tr <= context_size:
        if np.std(y_tr) < 1e-12:
            return np.full(n_q, float(y_tr[0]), dtype=np.float64)
        m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
        m.fit(X_tr_u, y_tr)
        return np.asarray(m.predict(X_q_u), dtype=np.float64)

    n_batches = min(n_batches, n_q)
    rng = np.random.default_rng(seed)
    proj_idx = rng.choice(n_tr, size=min(256, n_tr), replace=False)
    batch_ids = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3).fit_predict(
        sim_matrix[:, proj_idx]
    )
    preds = np.zeros(n_q, dtype=np.float64)
    for b in range(n_batches):
        q_idx = np.where(batch_ids == b)[0]
        if len(q_idx) == 0:
            continue
        batch_sim = sim_matrix[q_idx].mean(axis=0)
        ctx_idx = np.argpartition(batch_sim, -context_size)[-context_size:]
        y_ctx = y_tr[ctx_idx]
        if np.std(y_ctx) < 1e-12:
            preds[q_idx] = float(y_ctx[0])
            continue
        m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
        m.fit(X_tr_u[ctx_idx], y_ctx)
        preds[q_idx] = np.asarray(m.predict(X_q_u[q_idx]), dtype=np.float64)
    return preds


def batched_local_clf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_q: np.ndarray,
    sim_matrix: np.ndarray,
    backbone: str,
    device: str,
    n_classes: int = 2,
    context_size: int = 800,
    n_batches: int = 10,
    n_estimators: int = 2,
    feat_mask: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Run local leaf-proximity-retrieved TFM classification in clustered query batches."""
    X_tr_u = _apply_mask(X_tr, feat_mask)
    X_q_u = _apply_mask(X_q, feat_mask)
    n_tr, n_q = len(X_tr_u), len(X_q_u)
    if n_q == 0:
        return np.zeros(0, dtype=np.float64) if n_classes == 2 else np.zeros((0, n_classes), dtype=np.float64)

    if n_tr <= context_size:
        m = make_tfm_model(backbone, "classification", device, n_estimators=n_estimators, seed=seed)
        m.fit(X_tr_u, y_tr)
        probs = np.asarray(m.predict_proba(X_q_u), dtype=np.float64)
        if probs.shape[1] != n_classes:
            full_p = np.zeros((n_q, n_classes), dtype=np.float64)
            for j, c in enumerate(m.classes_):
                full_p[:, int(c)] = probs[:, j]
            probs = full_p
        return probs[:, 1] if n_classes == 2 else probs

    n_batches = min(n_batches, n_q)
    rng = np.random.default_rng(seed)
    proj_idx = rng.choice(n_tr, size=min(256, n_tr), replace=False)
    batch_ids = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3).fit_predict(
        sim_matrix[:, proj_idx]
    )
    probs_out = np.zeros((n_q, n_classes), dtype=np.float64)
    for b in range(n_batches):
        q_idx = np.where(batch_ids == b)[0]
        if len(q_idx) == 0:
            continue
        batch_sim = sim_matrix[q_idx].mean(axis=0)
        ctx_idx = np.argpartition(batch_sim, -context_size)[-context_size:]
        y_ctx = y_tr[ctx_idx]
        uniq = np.unique(y_ctx)
        if len(uniq) < 2:
            probs_out[q_idx, int(uniq[0])] = 1.0
        else:
            m = make_tfm_model(backbone, "classification", device, n_estimators=n_estimators, seed=seed)
            m.fit(X_tr_u[ctx_idx], y_ctx)
            p_b = np.asarray(m.predict_proba(X_q_u[q_idx]), dtype=np.float64)
            for j, c in enumerate(m.classes_):
                probs_out[q_idx, int(c)] = p_b[:, j]
    return probs_out[:, 1] if n_classes == 2 else probs_out


def _predict_local_neg_grad(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    oof_prob: np.ndarray,
    X_q: np.ndarray,
    sim_matrix: np.ndarray,
    backbone: str,
    device: str,
    n_classes: int,
    context_size: int = 800,
    n_batches: int = 10,
    n_estimators: int = 2,
    feat_mask: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Predict local negative log-loss gradients g = y - p_0 using shared Gain-Leaf batches."""
    X_tr_u = _apply_mask(X_tr, feat_mask)
    X_q_u = _apply_mask(X_q, feat_mask)
    n_tr, n_q = len(X_tr_u), len(X_q_u)
    if n_q == 0:
        return np.zeros(0, dtype=np.float64) if n_classes == 2 else np.zeros((0, n_classes), dtype=np.float64)

    if n_classes == 2:
        neg_grad = y_tr - oof_prob
        return batched_local_reg(
            X_tr, neg_grad, X_q, sim_matrix, backbone, device,
            context_size=context_size, n_batches=n_batches, n_estimators=n_estimators,
            feat_mask=feat_mask, seed=seed,
        )

    Y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    neg_grad = Y_oh - oof_prob

    if n_tr <= context_size:
        dg = np.zeros((n_q, n_classes), dtype=np.float64)
        for c in range(n_classes):
            if np.std(neg_grad[:, c]) < 1e-12:
                dg[:, c] = float(neg_grad[0, c])
                continue
            m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
            m.fit(X_tr_u, neg_grad[:, c])
            dg[:, c] = np.asarray(m.predict(X_q_u), dtype=np.float64)
        return dg

    n_batches = min(n_batches, n_q)
    rng = np.random.default_rng(seed)
    proj_idx = rng.choice(n_tr, size=min(256, n_tr), replace=False)
    batch_ids = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3).fit_predict(
        sim_matrix[:, proj_idx]
    )
    dg = np.zeros((n_q, n_classes), dtype=np.float64)
    for b in range(n_batches):
        q_idx = np.where(batch_ids == b)[0]
        if len(q_idx) == 0:
            continue
        batch_sim = sim_matrix[q_idx].mean(axis=0)
        ctx_idx = np.argpartition(batch_sim, -context_size)[-context_size:]
        for c in range(n_classes):
            y_c = neg_grad[ctx_idx, c]
            if np.std(y_c) < 1e-12:
                dg[q_idx, c] = float(y_c[0])
                continue
            m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
            m.fit(X_tr_u[ctx_idx], y_c)
            dg[q_idx, c] = np.asarray(m.predict(X_q_u[q_idx]), dtype=np.float64)
    return dg


def _apply_newton_step(
    F0: np.ndarray,
    prob0: np.ndarray,
    dg: np.ndarray,
    n_classes: int,
    tau_reg: float = 0.05,
    eta: float = 1.0,
) -> np.ndarray:
    if len(dg) == 0:
        return np.zeros(0, dtype=np.float64) if n_classes == 2 else np.zeros((0, n_classes), dtype=np.float64)
    hess = prob0 * (1.0 - prob0)
    F1 = F0 + eta * dg / (hess + tau_reg)
    return expit(F1) if n_classes == 2 else softmax(F1, axis=1)


def batched_local_multiclass_newton(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    oof_prob: np.ndarray,
    X_q: np.ndarray,
    test_F0: np.ndarray,
    test_prob0: np.ndarray,
    sim_matrix: np.ndarray,
    backbone: str,
    device: str,
    n_classes: int,
    context_size: int = 800,
    n_batches: int = 10,
    n_estimators: int = 2,
    feat_mask: np.ndarray | None = None,
    tau_reg: float = 0.05,
    eta: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Function-Space Damped Newton step in logit space with shared Gain-Leaf batches."""
    if eta == 0.0:
        return test_prob0.copy()
    dg = _predict_local_neg_grad(
        X_tr, y_tr, oof_prob, X_q, sim_matrix, backbone, device, n_classes,
        context_size=context_size, n_batches=n_batches, n_estimators=n_estimators,
        feat_mask=feat_mask, seed=seed,
    )
    return _apply_newton_step(test_F0, test_prob0, dg, n_classes, tau_reg=tau_reg, eta=eta)


def select_lambda_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    guide: dict,
    backbone: str,
    device: str,
    context_size: int = 800,
    n_estimators: int = 2,
    seed: int = 42,
) -> tuple[float, float]:
    """Leakage-free OOF validation selection of (lambda*, eta*) with zero extra TFM calls for eta."""
    n_tr = len(X_train)
    rng = np.random.default_rng(seed + 101)
    n_val = min(400, max(60, n_tr // 5))
    val_idx = rng.choice(n_tr, size=n_val, replace=False)
    ref_mask = np.ones(n_tr, dtype=bool)
    ref_mask[val_idx] = False
    ref_idx = np.where(ref_mask)[0]

    prox_val = compute_weighted_leaf_proximity(
        guide["train_leaves"][val_idx], guide["train_leaves"][ref_idx], guide["tree_weights"]
    )
    n_b = 1 if len(ref_idx) <= context_size else 5
    best_lam, best_eta, best_rmse = 1.0, 1.0, float("inf")
    for lam in [0.0, 0.5, 1.0]:
        r_ref = y_train[ref_idx] - lam * guide["oof_F"][ref_idx]
        r_hat = batched_local_reg(
            X_train[ref_idx], r_ref, X_train[val_idx], prox_val, backbone, device,
            context_size=context_size, n_batches=n_b, n_estimators=n_estimators,
            feat_mask=guide["feat_mask"], seed=seed,
        )
        eta_grid = [1.0] if lam == 0.0 else [0.0, 0.25, 0.5, 0.75, 1.0]
        for eta in eta_grid:
            y_hat = lam * guide["oof_F"][val_idx] + eta * r_hat
            rmse = root_mean_squared_error(y_train[val_idx], y_hat)
            if rmse < best_rmse:
                best_rmse = rmse
                best_lam = lam
                best_eta = eta
    return best_lam, best_eta


def select_mode_classification(
    X_train: np.ndarray,
    y_train: np.ndarray,
    guide: dict,
    backbone: str,
    device: str,
    n_classes: int,
    context_size: int = 800,
    n_estimators: int = 2,
    tau_reg: float = 0.05,
    eval_metric_name: str = "log_loss",
    seed: int = 42,
) -> tuple[float, float]:
    """Leakage-free stratified validation selection of (lambda*, eta*) aligned to task metric."""
    n_tr = len(X_train)
    n_val = min(400, max(60, n_tr // 5))
    try:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed + 101)
        ref_idx, val_idx = next(sss.split(X_train, y_train))
    except ValueError:
        rng = np.random.default_rng(seed + 101)
        val_idx = rng.choice(n_tr, size=n_val, replace=False)
        ref_mask = np.ones(n_tr, dtype=bool)
        ref_mask[val_idx] = False
        ref_idx = np.where(ref_mask)[0]

    use_auc = (eval_metric_name == "roc_auc") and (n_classes == 2) and (len(np.unique(y_train[val_idx])) == 2)

    def _loss_fn(y_v: np.ndarray, p_v: np.ndarray) -> float:
        p_c = np.clip(p_v, 1e-6, 1 - 1e-6)
        if use_auc:
            return float(1.0 - roc_auc_score(y_v, p_c))
        return float(log_loss(y_v, p_c, labels=list(range(n_classes))))

    prox_val = compute_weighted_leaf_proximity(
        guide["train_leaves"][val_idx], guide["train_leaves"][ref_idx], guide["tree_weights"]
    )
    n_b = 1 if len(ref_idx) <= context_size else 5

    # Candidate 1: Function-Space Damped Newton with 0-cost eta line search
    dg_val = _predict_local_neg_grad(
        X_train[ref_idx], y_train[ref_idx], guide["oof_prob"][ref_idx],
        X_train[val_idx], prox_val, backbone, device, n_classes=n_classes,
        context_size=context_size, n_batches=n_b, n_estimators=n_estimators,
        feat_mask=guide["feat_mask"], seed=seed,
    )
    best_eta, best_loss_newton = 0.0, float("inf")
    for eta in [0.0, 0.15, 0.3, 0.5, 0.75, 1.0]:
        p_eta = _apply_newton_step(
            guide["oof_F"][val_idx], guide["oof_prob"][val_idx], dg_val,
            n_classes=n_classes, tau_reg=tau_reg, eta=eta,
        )
        loss = _loss_fn(y_train[val_idx], p_eta)
        if loss < best_loss_newton:
            best_loss_newton = loss
            best_eta = eta

    # Candidate 0: Pure Gain-Leaf TFM (lambda=0) — require small margin on large-N to avoid noisy flips
    p_lam0 = batched_local_clf(
        X_train[ref_idx], y_train[ref_idx], X_train[val_idx], prox_val, backbone, device,
        n_classes=n_classes, context_size=context_size, n_batches=n_b,
        n_estimators=n_estimators, feat_mask=guide["feat_mask"], seed=seed,
    )
    loss_0 = _loss_fn(y_train[val_idx], p_lam0)
    margin = 0.0 if n_tr <= context_size else (1e-3 if use_auc else 5e-3)
    if loss_0 < best_loss_newton - margin:
        return 0.0, 1.0
    return 1.0, best_eta


def predict_guided_tfm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    guide: dict,
    backbone: str,
    device: str,
    task: str,
    n_classes: int,
    lam_star: float,
    eta_star: float = 1.0,
    context_size: int = 800,
    n_batches: int = 10,
    n_estimators: int = 2,
    seed: int = 42,
    test_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Run Guided-TFM inference on X_test (or a subset test_indices for deferral)."""
    if test_indices is not None:
        X_q = X_test[test_indices]
        test_leaves_q = guide["test_leaves"][test_indices]
        test_F_q = guide["test_F"][test_indices]
        test_prob_q = guide["test_prob"][test_indices]
    else:
        X_q = X_test
        test_leaves_q = guide["test_leaves"]
        test_F_q = guide["test_F"]
        test_prob_q = guide["test_prob"]

    leaf_prox = compute_weighted_leaf_proximity(test_leaves_q, guide["train_leaves"], guide["tree_weights"])
    if task == "regression":
        if lam_star > 0.0 and eta_star == 0.0:
            return lam_star * test_F_q
        r_tr = y_train - lam_star * guide["oof_F"]
        r_hat = batched_local_reg(
            X_train, r_tr, X_q, leaf_prox, backbone, device,
            context_size=context_size, n_batches=n_batches, n_estimators=n_estimators,
            feat_mask=guide["feat_mask"], seed=seed,
        )
        return lam_star * test_F_q + eta_star * r_hat

    if lam_star == 0.0:
        return batched_local_clf(
            X_train, y_train, X_q, leaf_prox, backbone, device,
            n_classes=n_classes, context_size=context_size, n_batches=n_batches,
            n_estimators=n_estimators, feat_mask=guide["feat_mask"], seed=seed,
        )
    return batched_local_multiclass_newton(
        X_train, y_train, guide["oof_prob"], X_q, test_F_q, test_prob_q,
        leaf_prox, backbone, device, n_classes=n_classes, context_size=context_size,
        n_batches=n_batches, n_estimators=n_estimators, feat_mask=guide["feat_mask"],
        eta=eta_star, seed=seed,
    )


def fit_predict_stacking(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    guide: dict,
    pred_tfm_test: np.ndarray,
    backbone: str,
    device: str,
    task: str,
    n_classes: int,
    context_size: int = 800,
    n_estimators: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Leakage-free Stacking baseline (LightGBM + Standalone TFM)."""
    rng = np.random.default_rng(seed)
    n_tr = len(X_train)

    if n_tr <= context_size:
        if task == "regression":
            tfm_oof = np.zeros(n_tr, dtype=np.float64)
            for tr_i, va_i in KFold(5, shuffle=True, random_state=seed).split(X_train):
                m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
                m.fit(X_train[tr_i], y_train[tr_i])
                tfm_oof[va_i] = m.predict(X_train[va_i])
            meta = RidgeCV(alphas=np.logspace(-6, 3, 19)).fit(np.column_stack([guide["oof_F"], tfm_oof]), y_train)
            return meta.predict(np.column_stack([guide["test_F"], pred_tfm_test]))

        tfm_oof = np.zeros(n_tr) if n_classes == 2 else np.zeros((n_tr, n_classes))
        for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_train, y_train):
            m = make_tfm_model(backbone, "classification", device, n_estimators=n_estimators, seed=seed)
            m.fit(X_train[tr_i], y_train[tr_i])
            p_v = np.asarray(m.predict_proba(X_train[va_i]), dtype=np.float64)
            if n_classes == 2:
                tfm_oof[va_i] = p_v[:, 1]
            else:
                for j, c in enumerate(m.classes_):
                    tfm_oof[va_i, int(c)] = p_v[:, j]
        if n_classes == 2:
            meta = LogisticRegression(C=1.0).fit(
                np.column_stack([guide["oof_F"], logit(np.clip(tfm_oof, 1e-5, 1 - 1e-5))]), y_train
            )
            return meta.predict_proba(
                np.column_stack([guide["test_F"], logit(np.clip(pred_tfm_test, 1e-5, 1 - 1e-5))])
            )[:, 1]
        best_w, best_ll = 0.5, float("inf")
        for w in np.linspace(0, 1, 21):
            ll = log_loss(
                y_train, np.clip(w * guide["oof_prob"] + (1 - w) * tfm_oof, 1e-6, 1 - 1e-6),
                labels=list(range(n_classes)),
            )
            if ll < best_ll:
                best_ll, best_w = ll, w
        return best_w * guide["test_prob"] + (1 - best_w) * pred_tfm_test

    val_sub = rng.choice(n_tr, size=min(1000, n_tr - context_size), replace=False)
    tr_mask = np.ones(n_tr, dtype=bool)
    tr_mask[val_sub] = False
    st_ctx = rng.choice(np.where(tr_mask)[0], size=context_size, replace=False)
    if task == "regression":
        m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
        m.fit(X_train[st_ctx], y_train[st_ctx])
        p_v = np.asarray(m.predict(X_train[val_sub]), dtype=np.float64)
        meta = RidgeCV(alphas=np.logspace(-6, 3, 19)).fit(np.column_stack([guide["oof_F"][val_sub], p_v]), y_train[val_sub])
        return meta.predict(np.column_stack([guide["test_F"], pred_tfm_test]))

    m = make_tfm_model(backbone, "classification", device, n_estimators=n_estimators, seed=seed)
    m.fit(X_train[st_ctx], y_train[st_ctx])
    p_v = np.asarray(m.predict_proba(X_train[val_sub]), dtype=np.float64)
    if n_classes == 2:
        meta = LogisticRegression(C=1.0).fit(
            np.column_stack([guide["oof_F"][val_sub], logit(np.clip(p_v[:, 1], 1e-5, 1 - 1e-5))]),
            y_train[val_sub],
        )
        return meta.predict_proba(
            np.column_stack([guide["test_F"], logit(np.clip(pred_tfm_test, 1e-5, 1 - 1e-5))])
        )[:, 1]

    p_v_full = np.zeros((len(val_sub), n_classes), dtype=np.float64)
    for j, c in enumerate(m.classes_):
        p_v_full[:, int(c)] = p_v[:, j]
    best_w, best_ll = 0.5, float("inf")
    for w in np.linspace(0, 1, 21):
        ll = log_loss(
            y_train[val_sub],
            np.clip(w * guide["oof_prob"][val_sub] + (1 - w) * p_v_full, 1e-6, 1 - 1e-6),
            labels=list(range(n_classes)),
        )
        if ll < best_ll:
            best_ll, best_w = ll, w
    return best_w * guide["test_prob"] + (1 - best_w) * pred_tfm_test


def fit_predict_pfn_boost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    pred_tfm_test: np.ndarray,
    backbone: str,
    device: str,
    task: str,
    n_classes: int,
    context_size: int = 800,
    n_estimators: int = 2,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """PFN-Boost baseline (TFM OOF predictions/logits -> LightGBM)."""
    sync_device(device)
    t0 = time.perf_counter()
    n_tr = len(X_train)
    rng = np.random.default_rng(seed + 7)

    if task == "regression":
        tfm_oof = np.zeros(n_tr, dtype=np.float64)
        for tr_i, va_i in KFold(n_splits, shuffle=True, random_state=seed).split(X_train):
            ctx_i = tr_i if len(tr_i) <= context_size else rng.choice(tr_i, size=context_size, replace=False)
            m = make_tfm_model(backbone, "regression", device, n_estimators=n_estimators, seed=seed)
            m.fit(X_train[ctx_i], y_train[ctx_i])
            tfm_oof[va_i] = m.predict(X_train[va_i])
        X_tr_aug = np.column_stack([X_train, tfm_oof])
        X_te_aug = np.column_stack([X_test, pred_tfm_test])
        n_est = 100 if n_tr < 1000 else 200
        gbdt = lgb.LGBMRegressor(
            n_estimators=n_est, learning_rate=0.05, num_leaves=15 if n_tr < 1000 else 31,
            colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=1, verbose=-1,
        ).fit(X_tr_aug, y_train)
        preds = gbdt.predict(X_te_aug)
    else:
        tfm_oof = np.zeros(n_tr) if n_classes == 2 else np.zeros((n_tr, n_classes))
        for tr_i, va_i in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X_train, y_train):
            ctx_i = tr_i if len(tr_i) <= context_size else rng.choice(tr_i, size=context_size, replace=False)
            m = make_tfm_model(backbone, "classification", device, n_estimators=n_estimators, seed=seed)
            m.fit(X_train[ctx_i], y_train[ctx_i])
            p_v = np.asarray(m.predict_proba(X_train[va_i]), dtype=np.float64)
            if n_classes == 2:
                tfm_oof[va_i] = p_v[:, 1]
            else:
                for j, c in enumerate(m.classes_):
                    tfm_oof[va_i, int(c)] = p_v[:, j]
        if n_classes == 2:
            oof_feat = logit(np.clip(tfm_oof, 1e-5, 1 - 1e-5))
            te_feat = logit(np.clip(pred_tfm_test, 1e-5, 1 - 1e-5))
        else:
            oof_feat = np.log(np.clip(tfm_oof, 1e-5, 1.0))
            te_feat = np.log(np.clip(pred_tfm_test, 1e-5, 1.0))
        X_tr_aug = np.column_stack([X_train, oof_feat])
        X_te_aug = np.column_stack([X_test, te_feat])
        n_est = 100 if n_tr < 1000 else 200
        gbdt = lgb.LGBMClassifier(
            n_estimators=n_est, learning_rate=0.05, num_leaves=15 if n_tr < 1000 else 31,
            colsample_bytree=0.8, subsample=0.8, random_state=seed, n_jobs=1, verbose=-1,
        ).fit(X_tr_aug, y_train)
        p_out = gbdt.predict_proba(X_te_aug)
        preds = p_out[:, 1] if n_classes == 2 else p_out

    sync_device(device)
    return preds, time.perf_counter() - t0


def evaluate_deferral_pareto(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    guide: dict,
    pred_v3_full: np.ndarray,
    t_guide: float,
    t_v3_full: float,
    backbone: str,
    device: str,
    task: str,
    n_classes: int,
    lam_star: float,
    score_fn,
    eta_star: float = 1.0,
    context_size: int = 800,
    n_batches: int = 10,
    n_estimators: int = 2,
    seed: int = 42,
    fractions: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
) -> list[dict]:
    """Measure Uncertainty-Gated vs Random deferral accuracy and real wall-clock latency."""
    n_test = len(X_test)
    rng = np.random.default_rng(seed + 999)
    ord_unc = np.argsort(-guide["uncertainty"])
    ord_rand = rng.permutation(n_test)

    rows = []
    for frac in fractions:
        k = int(round(frac * n_test))
        p_unc = guide["test_prob"].copy()
        p_rand = guide["test_prob"].copy()

        if k == 0:
            t_total = t_guide
        elif k >= n_test:
            p_unc[:] = pred_v3_full
            p_rand[:] = pred_v3_full
            t_total = t_guide + t_v3_full
        else:
            # Time actual TFM inference on the k deferred queries for accurate latency Pareto curve
            idx_k = ord_unc[:k]
            n_b = max(1, min(n_batches, int(np.ceil(frac * n_batches))))
            sync_device(device)
            t0 = time.perf_counter()
            pred_k = predict_guided_tfm(
                X_train, y_train, X_test, guide, backbone, device, task, n_classes,
                lam_star, eta_star=eta_star, context_size=context_size, n_batches=n_b,
                n_estimators=n_estimators, seed=seed, test_indices=idx_k,
            )
            sync_device(device)
            t_total = t_guide + (time.perf_counter() - t0)
            p_unc[idx_k] = pred_k
            p_rand[ord_rand[:k]] = pred_v3_full[ord_rand[:k]]

        s_unc = score_fn(y_test, p_unc)
        s_rand = score_fn(y_test, p_rand)
        rows.append({
            "defer_frac": float(frac),
            "n_deferred": int(k),
            "wall_clock_s": float(t_total),
            "ms_per_query": float(1000.0 * t_total / max(1, n_test)),
            "unc_scores": s_unc,
            "rand_scores": s_rand,
        })
    return rows
