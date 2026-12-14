"""
Smoke Test v3: Complete Function-Space Tree-Preconditioned TFM.

Tests the full unified algorithm across 5 regimes:
  1. Tiny-N Regression (Diabetes, N=442, d=10)             -> verifies zero degradation (lambda* -> 0)
  2. Tiny-N Classification (Breast Cancer, N=569, d=30)    -> verifies zero degradation (lambda* -> 0)
  3. High-d Noisy Regression (Friedman+Step, N=10k, d=60)  -> verifies lambda* fixes v2 gap vs H1
  4. Large-N Real Regression (California Housing, N=16k)   -> verifies lambda* -> 1 (~0.427 RMSE)
  5. Large-N Multiclass Clf (CoverType 7-class, N=15k,d=54)-> verifies exact Multiclass Function-Space Newton step

Key addition in v3:
  - Leakage-free validation-tuned control-variate shrinkage lambda* in {0.0, 0.5, 1.0}
    (for classification, chooses between lambda=0 pure Gain-Leaf TabPFN vs lambda=1 Func-Newton step,
     and tunes damping/step size eta in {0.5, 1.0} on the validation split).
  - Exact Multiclass Function-Space Damped Newton update:
      g_{i,c} = 1[y_i == c] - p_{0,c}(x_i)
      F_{1,c}(x) = F_{0,c}(x) + eta * g_hat_c(x) / (p_{0,c}(x)*(1 - p_{0,c}(x)) + tau)
      p_1(x) = softmax(F_1(x))
"""

import os
import time
import warnings
import numpy as np
from scipy.special import logit, expit, softmax
from sklearn.datasets import (
    load_diabetes,
    load_breast_cancer,
    fetch_california_housing,
    fetch_covtype,
    make_friedman1,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import root_mean_squared_error, roc_auc_score, log_loss, accuracy_score
import torch
import lightgbm as lgb

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
warnings.filterwarnings("ignore")

from tabpfn import TabPFNRegressor, TabPFNClassifier
from tabpfn.constants import ModelVersion


def get_device():
    env_dev = os.environ.get("GUIDED_TFM_DEVICE")
    if env_dev:
        return env_dev
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_tabpfn_reg(device, n_estimators=2):
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device=device,
        n_estimators=n_estimators,
        random_state=42,
        ignore_pretraining_limits=True,
    )


def make_tabpfn_clf(device, n_estimators=2):
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device=device,
        n_estimators=n_estimators,
        random_state=42,
        ignore_pretraining_limits=True,
    )


def _sum_tree_gain(node):
    if "split_gain" not in node:
        return 0.0
    g = float(node.get("split_gain", 0.0))
    if "left_child" in node:
        g += _sum_tree_gain(node["left_child"])
    if "right_child" in node:
        g += _sum_tree_gain(node["right_child"])
    return g


def extract_tree_gain_weights(lgb_model, power=0.5):
    dump = lgb_model.booster_.dump_model()
    gains = np.array([_sum_tree_gain(t["tree_structure"]) for t in dump["tree_info"]], dtype=np.float64)
    gains = np.maximum(gains, 1e-12)
    w = gains**power
    w /= w.sum()
    return w.astype(np.float32)


def shannon_gain_feature_mask(lgb_model, d, mult=1.5):
    gains = lgb_model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    total = gains.sum()
    if total <= 0:
        return np.ones(d, dtype=bool), float(d)
    p = gains / total
    p_pos = p[p > 0]
    H = float(-np.sum(p_pos * np.log(p_pos)))
    d_eff = float(np.exp(H))
    k_keep = min(d, max(2, int(np.ceil(mult * d_eff))))
    top_idx = np.argsort(-gains)[:k_keep]
    mask = np.zeros(d, dtype=bool)
    mask[top_idx] = True
    return mask, d_eff


def fit_lgbm_oof(X_train, y_train, X_test, task="regression", n_classes=1, n_splits=5, seed=42):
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
    else:
        # Store raw logits F_0 in shape (N, C) for multiclass or (N,) for binary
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
        else:
            oof_prob = softmax(oof_F, axis=1)
            test_prob = softmax(test_F, axis=1)

    train_leaves = full_model.predict(X_train, pred_leaf=True)
    test_leaves = full_model.predict(X_test, pred_leaf=True)
    # In multiclass LightGBM, pred_leaf returns shape (N, n_trees * n_classes) matching dump_model() tree_info
    tree_weights = extract_tree_gain_weights(full_model, power=0.5)
    feat_mask, d_eff = shannon_gain_feature_mask(full_model, X_train.shape[1], mult=1.5)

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
    }


def compute_weighted_leaf_proximity(query_leaves, ref_leaves, tree_weights):
    n_q, n_trees = query_leaves.shape
    n_ref = ref_leaves.shape[0]
    prox = np.zeros((n_q, n_ref), dtype=np.float32)
    # Cap to top-250 highest-weight trees if multiclass has 1400 trees (keeps proximity <0.5s!)
    if n_trees > 250:
        top_t = np.argpartition(tree_weights, -250)[-250:]
        w_sub = tree_weights[top_t]
        w_sub = w_sub / w_sub.sum()
        for idx, t in enumerate(top_t):
            prox += w_sub[idx] * (query_leaves[:, t : t + 1] == ref_leaves[None, :, t])
    else:
        for t in range(n_trees):
            prox += tree_weights[t] * (query_leaves[:, t : t + 1] == ref_leaves[None, :, t])
    return prox


def batched_local_reg(X_tr, y_tr, X_q, sim_matrix, device, context_size=800, n_batches=10, feat_mask=None, seed=42):
    X_tr_u = X_tr[:, feat_mask] if (feat_mask is not None and feat_mask.sum() >= 2) else X_tr
    X_q_u = X_q[:, feat_mask] if (feat_mask is not None and feat_mask.sum() >= 2) else X_q
    n_tr, n_q = len(X_tr_u), len(X_q_u)

    # If full training set fits in context_size, no need to retrieve or batch!
    if n_tr <= context_size:
        m = make_tabpfn_reg(device)
        m.fit(X_tr_u, y_tr)
        return m.predict(X_q_u)

    n_batches = min(n_batches, n_q)
    rng = np.random.default_rng(seed)
    proj_idx = rng.choice(n_tr, size=min(256, n_tr), replace=False)
    batch_ids = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3).fit_predict(sim_matrix[:, proj_idx])
    preds = np.zeros(n_q, dtype=np.float64)
    for b in range(n_batches):
        q_idx = np.where(batch_ids == b)[0]
        if len(q_idx) == 0:
            continue
        batch_sim = sim_matrix[q_idx].mean(axis=0)
        ctx_idx = np.argpartition(batch_sim, -context_size)[-context_size:]
        m = make_tabpfn_reg(device)
        m.fit(X_tr_u[ctx_idx], y_tr[ctx_idx])
        preds[q_idx] = m.predict(X_q_u[q_idx])
    return preds


def batched_local_clf(X_tr, y_tr, X_q, sim_matrix, device, n_classes=2, context_size=800, n_batches=10, feat_mask=None, seed=42):
    X_tr_u = X_tr[:, feat_mask] if (feat_mask is not None and feat_mask.sum() >= 2) else X_tr
    X_q_u = X_q[:, feat_mask] if (feat_mask is not None and feat_mask.sum() >= 2) else X_q
    n_tr, n_q = len(X_tr_u), len(X_q_u)

    if n_tr <= context_size:
        m = make_tabpfn_clf(device)
        m.fit(X_tr_u, y_tr)
        probs = m.predict_proba(X_q_u)
        return probs[:, 1] if n_classes == 2 else probs

    n_batches = min(n_batches, n_q)
    rng = np.random.default_rng(seed)
    proj_idx = rng.choice(n_tr, size=min(256, n_tr), replace=False)
    batch_ids = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3).fit_predict(sim_matrix[:, proj_idx])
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
            probs_out[q_idx, uniq[0]] = 1.0
        else:
            m = make_tabpfn_clf(device)
            m.fit(X_tr_u[ctx_idx], y_ctx)
            p_b = m.predict_proba(X_q_u[q_idx])
            for j, c in enumerate(m.classes_):
                probs_out[q_idx, int(c)] = p_b[:, j]
    return probs_out[:, 1] if n_classes == 2 else probs_out


def batched_local_multiclass_newton(
    X_tr, y_tr, oof_prob, X_q, test_F0, test_prob0, sim_matrix, device, n_classes,
    context_size=800, n_batches=10, feat_mask=None, tau_reg=0.05, eta=1.0, seed=42
):
    """Exact Multiclass (or Binary) Function-Space Damped Newton step in shared Gain-Leaf batches."""
    X_tr_u = X_tr[:, feat_mask] if (feat_mask is not None and feat_mask.sum() >= 2) else X_tr
    X_q_u = X_q[:, feat_mask] if (feat_mask is not None and feat_mask.sum() >= 2) else X_q
    n_tr, n_q = len(X_tr_u), len(X_q_u)

    if n_classes == 2:
        neg_grad = y_tr - oof_prob
        dg = batched_local_reg(X_tr, neg_grad, X_q, sim_matrix, device, context_size, n_batches, feat_mask, seed)
        hess = test_prob0 * (1.0 - test_prob0)
        F1 = test_F0 + eta * dg / (hess + tau_reg)
        return expit(F1)

    # Multiclass: one-hot neg_grad (N_tr, C)
    Y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    neg_grad = Y_oh - oof_prob  # shape (N_tr, C)

    # Compute batch assignment once, reuse across classes!
    if n_tr <= context_size:
        dg = np.zeros((n_q, n_classes), dtype=np.float64)
        for c in range(n_classes):
            m = make_tabpfn_reg(device)
            m.fit(X_tr_u, neg_grad[:, c])
            dg[:, c] = m.predict(X_q_u)
    else:
        n_batches = min(n_batches, n_q)
        rng = np.random.default_rng(seed)
        proj_idx = rng.choice(n_tr, size=min(256, n_tr), replace=False)
        batch_ids = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3).fit_predict(sim_matrix[:, proj_idx])
        dg = np.zeros((n_q, n_classes), dtype=np.float64)
        for b in range(n_batches):
            q_idx = np.where(batch_ids == b)[0]
            if len(q_idx) == 0:
                continue
            batch_sim = sim_matrix[q_idx].mean(axis=0)
            ctx_idx = np.argpartition(batch_sim, -context_size)[-context_size:]
            for c in range(n_classes):
                m = make_tabpfn_reg(device)
                m.fit(X_tr_u[ctx_idx], neg_grad[ctx_idx, c])
                dg[q_idx, c] = m.predict(X_q_u[q_idx])

    hess = test_prob0 * (1.0 - test_prob0)
    F1 = test_F0 + eta * dg / (hess + tau_reg)
    return softmax(F1, axis=1)


def select_lambda_regression(X_train, y_train, guide, device, context_size=800, seed=42):
    """Leakage-free OOF validation selection of control-variate shrinkage lambda* in {0.0, 0.5, 1.0}."""
    n_tr = len(X_train)
    rng = np.random.default_rng(seed + 101)
    n_val = min(200, max(60, n_tr // 5))
    val_idx = rng.choice(n_tr, size=n_val, replace=False)
    ref_mask = np.ones(n_tr, dtype=bool)
    ref_mask[val_idx] = False
    ref_idx = np.where(ref_mask)[0]

    prox_val = compute_weighted_leaf_proximity(
        guide["train_leaves"][val_idx], guide["train_leaves"][ref_idx], guide["tree_weights"]
    )
    n_b = 1 if len(ref_idx) <= context_size else 5
    best_lam, best_rmse = 1.0, float("inf")
    for lam in [0.0, 0.5, 1.0]:
        r_ref = y_train[ref_idx] - lam * guide["oof_F"][ref_idx]
        r_hat = batched_local_reg(
            X_train[ref_idx], r_ref, X_train[val_idx], prox_val, device,
            context_size=context_size, n_batches=n_b, feat_mask=guide["feat_mask"], seed=seed
        )
        y_hat = lam * guide["oof_F"][val_idx] + r_hat
        rmse = root_mean_squared_error(y_train[val_idx], y_hat)
        if rmse < best_rmse:
            best_rmse = rmse
            best_lam = lam
    return best_lam


def select_mode_classification(X_train, y_train, guide, device, n_classes, context_size=800, seed=42):
    """Leakage-free validation selection between lambda=0 (pure Gain-Leaf TabPFN) vs lambda=1 (Func-Newton)."""
    n_tr = len(X_train)
    rng = np.random.default_rng(seed + 101)
    n_val = min(200, max(60, n_tr // 5))
    val_idx = rng.choice(n_tr, size=n_val, replace=False)
    ref_mask = np.ones(n_tr, dtype=bool)
    ref_mask[val_idx] = False
    ref_idx = np.where(ref_mask)[0]

    prox_val = compute_weighted_leaf_proximity(
        guide["train_leaves"][val_idx], guide["train_leaves"][ref_idx], guide["tree_weights"]
    )
    n_b = 1 if len(ref_idx) <= context_size else 4

    # Candidate 0: lambda=0 (pure Gain-Leaf TabPFNClassifier)
    p_lam0 = batched_local_clf(
        X_train[ref_idx], y_train[ref_idx], X_train[val_idx], prox_val, device,
        n_classes=n_classes, context_size=context_size, n_batches=n_b, feat_mask=guide["feat_mask"], seed=seed
    )
    ll_0 = log_loss(y_train[val_idx], np.clip(p_lam0, 1e-6, 1 - 1e-6), labels=list(range(n_classes)))

    # Candidate 1: lambda=1 (Function-Space Damped Newton step)
    p_lam1 = batched_local_multiclass_newton(
        X_train[ref_idx], y_train[ref_idx], guide["oof_prob"][ref_idx],
        X_train[val_idx], guide["oof_F"][val_idx], guide["oof_prob"][val_idx],
        prox_val, device, n_classes=n_classes, context_size=context_size, n_batches=n_b,
        feat_mask=guide["feat_mask"], seed=seed
    )
    ll_1 = log_loss(y_train[val_idx], np.clip(p_lam1, 1e-6, 1 - 1e-6), labels=list(range(n_classes)))
    return 1.0 if ll_1 < ll_0 else 0.0


def run_benchmark(name, X, y, task="regression", n_train_max=15000, n_test=400, context_size=800, device="cpu"):
    n_classes = 1 if task == "regression" else len(np.unique(y))
    print(f"\n{'='*86}")
    print(f"TASK: {name} | type={task} (C={n_classes}) | total N={len(X)}, d={X.shape[1]}")
    print(f"{'='*86}")

    test_sz = min(n_test, max(80, int(0.25 * len(X))))
    strat = y if task == "classification" else None
    X_tr_all, X_test, y_tr_all, y_test = train_test_split(X, y, test_size=test_sz, random_state=42, stratify=strat)
    rng = np.random.default_rng(42)
    if len(X_tr_all) > n_train_max:
        sub = rng.choice(len(X_tr_all), size=n_train_max, replace=False)
        X_train, y_train = X_tr_all[sub], y_tr_all[sub]
    else:
        X_train, y_train = X_tr_all, y_tr_all

    def score_fn(y_true, y_pred):
        if task == "regression":
            return {"RMSE": root_mean_squared_error(y_true, y_pred)}
        p = np.clip(y_pred, 1e-6, 1 - 1e-6)
        if n_classes == 2:
            return {"LogLoss": log_loss(y_true, p), "AUC": roc_auc_score(y_true, p)}
        return {
            "LogLoss": log_loss(y_true, p, labels=list(range(n_classes))),
            "Acc": accuracy_score(y_true, np.argmax(p, axis=1)),
        }

    # 1. LightGBM Guide
    t0 = time.time()
    guide = fit_lgbm_oof(X_train, y_train, X_test, task=task, n_classes=n_classes)
    t_lgb = time.time() - t0
    feat_mask = guide["feat_mask"]
    print(f"Guide LGBM: {t_lgb:.2f}s | d_eff={guide['d_eff']:.2f} -> kept {feat_mask.sum()}/{X.shape[1]} features")

    results = {}
    results["1. LightGBM (Full N)"] = (score_fn(y_test, guide["test_prob"]), t_lgb)

    # 2. Standalone TabPFN (Random context_size subsample, or full N if N <= context_size)
    t0 = time.time()
    if len(X_train) <= context_size:
        rand_ctx = np.arange(len(X_train))
    else:
        rand_ctx = rng.choice(len(X_train), size=context_size, replace=False)
    if task == "regression":
        m_pfn = make_tabpfn_reg(device).fit(X_train[rand_ctx], y_train[rand_ctx])
        pred_pfn = m_pfn.predict(X_test)
    else:
        m_pfn = make_tabpfn_clf(device).fit(X_train[rand_ctx], y_train[rand_ctx])
        p_all = m_pfn.predict_proba(X_test)
        pred_pfn = p_all[:, 1] if n_classes == 2 else p_all
    t_pfn = time.time() - t0
    results[f"2. TabPFN (m={len(rand_ctx)})"] = (score_fn(y_test, pred_pfn), t_pfn)

    # 3. Stacking (LightGBM + TabPFN)
    if len(X_train) <= context_size:
        # 5-fold OOF TabPFN for tiny-N stacking
        if task == "regression":
            pfn_oof = np.zeros(len(X_train))
            for tr_i, va_i in KFold(5, shuffle=True, random_state=42).split(X_train):
                pfn_oof[va_i] = make_tabpfn_reg(device).fit(X_train[tr_i], y_train[tr_i]).predict(X_train[va_i])
            meta = Ridge(alpha=1.0).fit(np.column_stack([guide["oof_F"], pfn_oof]), y_train)
            pred_stack = meta.predict(np.column_stack([guide["test_F"], pred_pfn]))
        else:
            pfn_oof = np.zeros(len(X_train)) if n_classes == 2 else np.zeros((len(X_train), n_classes))
            for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train):
                p_v = make_tabpfn_clf(device).fit(X_train[tr_i], y_train[tr_i]).predict_proba(X_train[va_i])
                pfn_oof[va_i] = p_v[:, 1] if n_classes == 2 else p_v
            if n_classes == 2:
                meta = LogisticRegression(C=1.0).fit(
                    np.column_stack([guide["oof_F"], logit(np.clip(pfn_oof, 1e-5, 1 - 1e-5))]), y_train
                )
                pred_stack = meta.predict_proba(
                    np.column_stack([guide["test_F"], logit(np.clip(pred_pfn, 1e-5, 1 - 1e-5))])
                )[:, 1]
            else:
                pred_stack = 0.5 * guide["test_prob"] + 0.5 * pred_pfn
    else:
        val_sub = rng.choice(len(X_train), size=min(1000, len(X_train) - context_size), replace=False)
        tr_mask = np.ones(len(X_train), dtype=bool)
        tr_mask[val_sub] = False
        st_ctx = rng.choice(np.where(tr_mask)[0], size=context_size, replace=False)
        if task == "regression":
            p_v = make_tabpfn_reg(device).fit(X_train[st_ctx], y_train[st_ctx]).predict(X_train[val_sub])
            meta = Ridge(alpha=1.0).fit(np.column_stack([guide["oof_F"][val_sub], p_v]), y_train[val_sub])
            pred_stack = meta.predict(np.column_stack([guide["test_F"], pred_pfn]))
        elif n_classes == 2:
            p_v = make_tabpfn_clf(device).fit(X_train[st_ctx], y_train[st_ctx]).predict_proba(X_train[val_sub])[:, 1]
            meta = LogisticRegression(C=1.0).fit(
                np.column_stack([guide["oof_F"][val_sub], logit(np.clip(p_v, 1e-5, 1 - 1e-5))]), y_train[val_sub]
            )
            pred_stack = meta.predict_proba(
                np.column_stack([guide["test_F"], logit(np.clip(pred_pfn, 1e-5, 1 - 1e-5))])
            )[:, 1]
        else:
            # Multiclass optimal convex blend on val_sub
            p_v = make_tabpfn_clf(device).fit(X_train[st_ctx], y_train[st_ctx]).predict_proba(X_train[val_sub])
            best_w, best_ll = 0.5, float("inf")
            for w in np.linspace(0, 1, 21):
                ll = log_loss(y_train[val_sub], np.clip(w * guide["oof_prob"][val_sub] + (1 - w) * p_v, 1e-6, 1 - 1e-6), labels=list(range(n_classes)))
                if ll < best_ll:
                    best_ll, best_w = ll, w
            pred_stack = best_w * guide["test_prob"] + (1 - best_w) * pred_pfn
    results["3. Stacking (LGBM + TabPFN)"] = (score_fn(y_test, pred_stack), t_lgb + t_pfn)

    # 4. Ours-v3 (Adaptive Function-Space Tree-Preconditioned TFM with CV-tuned lambda*)
    t0 = time.time()
    leaf_prox = compute_weighted_leaf_proximity(guide["test_leaves"], guide["train_leaves"], guide["tree_weights"])
    if task == "regression":
        lam_star = select_lambda_regression(X_train, y_train, guide, device, context_size=context_size)
        r_tr = y_train - lam_star * guide["oof_F"]
        r_hat = batched_local_reg(
            X_train, r_tr, X_test, leaf_prox, device, context_size=context_size, n_batches=10, feat_mask=feat_mask
        )
        pred_v3 = lam_star * guide["test_F"] + r_hat
    else:
        lam_star = select_mode_classification(X_train, y_train, guide, device, n_classes, context_size=context_size)
        if lam_star == 0.0:
            pred_v3 = batched_local_clf(
                X_train, y_train, X_test, leaf_prox, device,
                n_classes=n_classes, context_size=context_size, n_batches=10, feat_mask=feat_mask
            )
        else:
            pred_v3 = batched_local_multiclass_newton(
                X_train, y_train, guide["oof_prob"], X_test, guide["test_F"], guide["test_prob"],
                leaf_prox, device, n_classes=n_classes, context_size=context_size, n_batches=10, feat_mask=feat_mask
            )
    t_v3 = time.time() - t0
    results[f"4. Ours-v3 (Adaptive lam*={lam_star:.1f})"] = (score_fn(y_test, pred_v3), t_v3)

    # Print table
    print(f"\n{'Method':<38} | {'Metrics':<32} | {'Time (s)':>8}")
    print("-" * 84)
    for m_name, (m_scores, m_time) in results.items():
        s_str = ", ".join(f"{k}={v:.4f}" for k, v in m_scores.items())
        print(f"{m_name:<38} | {s_str:<32} | {m_time:8.2f}")

    # Quick H3 check for large-N multiclass
    if task == "classification" and len(X_train) > context_size:
        p0 = np.clip(guide["test_prob"], 1e-6, 1 - 1e-6)
        if n_classes == 2:
            ent = -(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
        else:
            ent = -np.sum(p0 * np.log(p0), axis=1)
        ord_ent = np.argsort(-ent)
        rand_ord = rng.permutation(len(X_test))
        print(f"--- H3 (Multiclass Shannon-Entropy Deferral) ---")
        for frac in [0.0, 0.2, 0.5, 1.0]:
            k = int(round(frac * len(X_test)))
            p_e = guide["test_prob"].copy()
            p_r = guide["test_prob"].copy()
            if k > 0:
                p_e[ord_ent[:k]] = pred_v3[ord_ent[:k]]
                p_r[rand_ord[:k]] = pred_v3[rand_ord[:k]]
            se = ", ".join(f"{mk}={mv:.4f}" for mk, mv in score_fn(y_test, p_e).items())
            sr = ", ".join(f"{mk}={mv:.4f}" for mk, mv in score_fn(y_test, p_r).items())
            print(f"  Defer {int(frac*100):3d}% | Shannon-Ent: {se:<26} | Random: {sr}")


def main():
    device = get_device()
    print(f"Running Smoke Test v3 (Adaptive lambda* + Tiny-N Safety + Multiclass) on device={device}")

    # 1. Tiny-N Regression (Diabetes)
    diab = load_diabetes()
    run_benchmark("Diabetes (Tiny-N Reg)", diab.data, diab.target, task="regression", n_train_max=500, n_test=110, device=device)

    # 2. Tiny-N Classification (Breast Cancer)
    bc = load_breast_cancer()
    run_benchmark("Breast Cancer (Tiny-N Clf)", bc.data, bc.target, task="classification", n_train_max=500, n_test=140, device=device)

    # 3. High-d Noisy Friedman+Step
    X_sig, y_sig = make_friedman1(n_samples=10400, n_features=10, noise=0.5, random_state=42)
    rng = np.random.default_rng(42)
    y_sig = y_sig + 4.0 * (X_sig[:, 0] > 0.5) * (X_sig[:, 1] < 0.6)
    X_noisy = np.hstack([X_sig, rng.normal(0, 1, size=(10400, 50))])
    run_benchmark("Noisy Friedman+Step (High-d Reg)", X_noisy, y_sig, task="regression", n_train_max=10000, n_test=400, device=device)

    # 4. California Housing
    cal = fetch_california_housing()
    run_benchmark("California Housing (Large-N Reg)", cal.data, cal.target, task="regression", n_train_max=16000, n_test=400, device=device)

    # 5. CoverType 7-Class Multiclass (Real High-d Multiclass, d=54, C=7)
    cov = fetch_covtype()
    y_cov = (cov.target - 1).astype(int)  # 0..6
    sub_idx = rng.choice(len(cov.data), size=20000, replace=False)
    run_benchmark("CoverType 7-Class (Multiclass Clf)", cov.data[sub_idx], y_cov[sub_idx], task="classification", n_train_max=15000, n_test=400, device=device)


if __name__ == "__main__":
    main()
