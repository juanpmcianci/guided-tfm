"""
Smoke Test v2: Function-Space & Information-Theoretic Tree-Preconditioned TFM.

Upgrades over v1:
  1. Shannon Gain-Entropy Feature Pruning:
       p_j = gain_j / sum(gain), H(p) = -sum p_j log p_j, d_eff = exp(H(p)).
       Automatically keeps top ceil(1.5 * d_eff) features (drops pure noise columns).
  2. Gain-Weighted Leaf Proximity Kernel:
       s_info(x, x_i) = sum_t w_t * 1[leaf_t(x) == leaf_t(x_i)], w_t proportional to sqrt(Gain_t).
  3. Exact Function-Space Preconditioning (Learned Prior Mean + Functional Newton/Gradient Step):
       F_0(x) = guide OOF in function space (raw target for reg; logit for clf).
       g_i = -dL/dF(x_i) = y_i - pred_0(x_i).
       TabPFNRegressor predicts smooth functional step Delta_F(x) in local gain-weighted leaf context.
       Regression:     F_1(x) = F_0(x) + Delta_F(x)
       Classification: F_1(x) = F_0(x) + Delta_F(x) / (p_0(1 - p_0) + tau_reg),  p_1 = sigmoid(F_1)
  4. Unified Conditional-Entropy / Reducible-Signal Deferral (H3):
       Tests both local residual entropy sigma_leaf(x) and local reducible bias |b_leaf(x)|
       for regression, and Shannon predictive entropy H(p_0(x)) for classification.
"""

import os
import time
import warnings
import numpy as np
from scipy.special import logit, expit
from sklearn.datasets import fetch_california_housing, fetch_covtype, make_friedman1
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import root_mean_squared_error, roc_auc_score, log_loss
import torch
import lightgbm as lgb

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
warnings.filterwarnings("ignore")

from tabpfn import TabPFNRegressor, TabPFNClassifier
from tabpfn.constants import ModelVersion


def get_device():
    if torch.cuda.is_available():
        return "cuda"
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
    """Recursively sum split_gain in a LightGBM tree dict."""
    if "split_gain" not in node:
        return 0.0
    g = float(node.get("split_gain", 0.0))
    if "left_child" in node:
        g += _sum_tree_gain(node["left_child"])
    if "right_child" in node:
        g += _sum_tree_gain(node["right_child"])
    return g


def extract_tree_gain_weights(lgb_model, power=0.5):
    """Extract normalized gain weights w_t proportional to (Gain_t)^power for each tree."""
    dump = lgb_model.booster_.dump_model()
    gains = np.array([_sum_tree_gain(t["tree_structure"]) for t in dump["tree_info"]], dtype=np.float64)
    gains = np.maximum(gains, 1e-12)
    w = gains**power
    w /= w.sum()
    t_eff = float(np.exp(-np.sum(w * np.log(np.maximum(w, 1e-12)))))
    return w.astype(np.float32), t_eff


def shannon_gain_feature_mask(lgb_model, d, mult=1.5):
    """
    Compute Shannon entropy of normalized feature gain importances:
      p_j = gain_j / sum(gain),  d_eff = exp(H(p))
    Keep top min(d, max(2, ceil(mult * d_eff))) features.
    """
    gains = lgb_model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    total = gains.sum()
    if total <= 0:
        return np.ones(d, dtype=bool), float(d), float(np.log(d))
    p = gains / total
    p_pos = p[p > 0]
    H = float(-np.sum(p_pos * np.log(p_pos)))
    d_eff = float(np.exp(H))
    k_keep = min(d, max(2, int(np.ceil(mult * d_eff))))
    top_idx = np.argsort(-gains)[:k_keep]
    mask = np.zeros(d, dtype=bool)
    mask[top_idx] = True
    return mask, d_eff, H


def fit_lgbm_oof(X_train, y_train, X_test, task="regression", n_splits=5, seed=42):
    """Fit fast CPU LightGBM with K-fold OOF predictions, test predictions, gain weights, and leaves."""
    n_train = len(X_train)
    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_fold_preds = np.zeros((n_splits, len(X_test)), dtype=np.float64)

    if task == "regression":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splitter = kf.split(X_train)
    else:
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splitter = kf.split(X_train, y_train)

    params = dict(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )

    for fold, (tr_idx, va_idx) in enumerate(splitter):
        if task == "regression":
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train[tr_idx], y_train[tr_idx])
            oof_preds[va_idx] = model.predict(X_train[va_idx])
            test_fold_preds[fold] = model.predict(X_test)
        else:
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train[tr_idx], y_train[tr_idx])
            oof_preds[va_idx] = model.predict_proba(X_train[va_idx])[:, 1]
            test_fold_preds[fold] = model.predict_proba(X_test)[:, 1]

    if task == "regression":
        full_model = lgb.LGBMRegressor(**params)
    else:
        full_model = lgb.LGBMClassifier(**params)
    full_model.fit(X_train, y_train)

    test_pred = test_fold_preds.mean(axis=0)
    fold_std = test_fold_preds.std(axis=0)

    train_leaves = full_model.predict(X_train, pred_leaf=True)
    test_leaves = full_model.predict(X_test, pred_leaf=True)
    tree_weights, t_eff = extract_tree_gain_weights(full_model, power=0.5)
    feat_mask, d_eff, H_gain = shannon_gain_feature_mask(full_model, X_train.shape[1], mult=1.5)

    return {
        "oof": oof_preds,
        "test_pred": test_pred,
        "fold_std": fold_std,
        "train_leaves": train_leaves,
        "test_leaves": test_leaves,
        "tree_weights": tree_weights,
        "t_eff": t_eff,
        "feat_mask": feat_mask,
        "d_eff": d_eff,
        "H_gain": H_gain,
    }


def compute_weighted_leaf_proximity(test_leaves, train_leaves, tree_weights):
    """Gain-weighted tree leaf co-occurrence proximity matrix: (n_test, n_train)."""
    n_test, n_trees = test_leaves.shape
    n_train = train_leaves.shape[0]
    prox = np.zeros((n_test, n_train), dtype=np.float32)
    for t in range(n_trees):
        w = tree_weights[t]
        if w > 0:
            prox += w * (test_leaves[:, t : t + 1] == train_leaves[None, :, t])
    return prox


def batched_local_tabpfn(
    X_train,
    y_train,
    X_test,
    sim_matrix,
    device,
    task="regression",
    context_size=800,
    n_batches=10,
    feature_mask=None,
    seed=42,
):
    if feature_mask is not None and feature_mask.sum() >= 2:
        X_tr_use = X_train[:, feature_mask]
        X_te_use = X_test[:, feature_mask]
    else:
        X_tr_use = X_train
        X_te_use = X_test

    n_test = len(X_test)
    n_batches = min(n_batches, n_test)
    rng = np.random.default_rng(seed)
    proj_dim = min(256, sim_matrix.shape[1])
    proj_idx = rng.choice(sim_matrix.shape[1], size=proj_dim, replace=False)
    km = MiniBatchKMeans(n_clusters=n_batches, random_state=seed, n_init=3)
    batch_ids = km.fit_predict(sim_matrix[:, proj_idx])

    preds = np.zeros(n_test, dtype=np.float64)
    for b in range(n_batches):
        q_idx = np.where(batch_ids == b)[0]
        if len(q_idx) == 0:
            continue
        batch_sim = sim_matrix[q_idx].mean(axis=0)
        ctx_idx = np.argpartition(batch_sim, -context_size)[-context_size:]

        if task == "regression":
            model = make_tabpfn_reg(device)
            model.fit(X_tr_use[ctx_idx], y_train[ctx_idx])
            preds[q_idx] = model.predict(X_te_use[q_idx])
        else:
            y_ctx = y_train[ctx_idx]
            if len(np.unique(y_ctx)) < 2:
                preds[q_idx] = float(y_ctx[0])
            else:
                model = make_tabpfn_clf(device)
                model.fit(X_tr_use[ctx_idx], y_ctx)
                preds[q_idx] = model.predict_proba(X_te_use[q_idx])[:, 1]
    return preds


def run_benchmark(name, X, y, task="regression", n_train_max=15000, n_test=400, context_size=800, device="cpu"):
    print(f"\n{'='*82}")
    print(f"TASK: {name} | type={task} | total N={len(X)}, d={X.shape[1]} | device={device}")
    print(f"{'='*82}")

    strat = y if task == "classification" else None
    X_tr_all, X_test, y_tr_all, y_test = train_test_split(
        X, y, test_size=n_test, random_state=42, stratify=strat
    )
    if len(X_tr_all) > n_train_max:
        rng = np.random.default_rng(42)
        sub = rng.choice(len(X_tr_all), size=n_train_max, replace=False)
        X_train, y_train = X_tr_all[sub], y_tr_all[sub]
    else:
        X_train, y_train = X_tr_all, y_tr_all

    def score_fn(y_true, y_pred):
        if task == "regression":
            return {"RMSE": root_mean_squared_error(y_true, y_pred)}
        else:
            p = np.clip(y_pred, 1e-6, 1 - 1e-6)
            return {"LogLoss": log_loss(y_true, p), "AUC": roc_auc_score(y_true, p)}

    results = {}

    # 1. Fast CPU Guide: LightGBM (full N_train)
    t0 = time.time()
    guide = fit_lgbm_oof(X_train, y_train, X_test, task=task)
    t_lgb = time.time() - t0
    feat_mask = guide["feat_mask"]
    print(
        f"Guide LGBM: {t_lgb:.2f}s | H_gain={guide['H_gain']:.2f}, d_eff={guide['d_eff']:.2f} "
        f"-> kept {feat_mask.sum()}/{X.shape[1]} features | T_eff={guide['t_eff']:.1f}/200"
    )
    results["1. LightGBM (Full N)"] = (score_fn(y_test, guide["test_pred"]), t_lgb)

    # 2. Standalone TabPFN (Random context_size subsample, all features)
    rng = np.random.default_rng(42)
    rand_ctx = rng.choice(len(X_train), size=context_size, replace=False)
    t0 = time.time()
    if task == "regression":
        pfn_rand = make_tabpfn_reg(device)
        pfn_rand.fit(X_train[rand_ctx], y_train[rand_ctx])
        pred_pfn_rand = pfn_rand.predict(X_test)
    else:
        pfn_rand = make_tabpfn_clf(device)
        pfn_rand.fit(X_train[rand_ctx], y_train[rand_ctx])
        pred_pfn_rand = pfn_rand.predict_proba(X_test)[:, 1]
    t_pfn = time.time() - t0
    results[f"2. TabPFN (Rand m={context_size})"] = (score_fn(y_test, pred_pfn_rand), t_pfn)

    # 3. Stacking (LGBM + TabPFN)
    val_sub = rng.choice(len(X_train), size=min(1500, len(X_train) - context_size), replace=False)
    tr_sub_mask = np.ones(len(X_train), dtype=bool)
    tr_sub_mask[val_sub] = False
    tr_pool = np.where(tr_sub_mask)[0]
    stack_ctx = rng.choice(tr_pool, size=context_size, replace=False)
    if task == "regression":
        pfn_st = make_tabpfn_reg(device)
        pfn_st.fit(X_train[stack_ctx], y_train[stack_ctx])
        pfn_val_pred = pfn_st.predict(X_train[val_sub])
        meta = Ridge(alpha=1.0).fit(
            np.column_stack([guide["oof"][val_sub], pfn_val_pred]), y_train[val_sub]
        )
        pred_stack = meta.predict(np.column_stack([guide["test_pred"], pred_pfn_rand]))
    else:
        pfn_st = make_tabpfn_clf(device)
        pfn_st.fit(X_train[stack_ctx], y_train[stack_ctx])
        pfn_val_pred = pfn_st.predict_proba(X_train[val_sub])[:, 1]
        meta = LogisticRegression(C=1.0).fit(
            np.column_stack([
                logit(np.clip(guide["oof"][val_sub], 1e-5, 1 - 1e-5)),
                logit(np.clip(pfn_val_pred, 1e-5, 1 - 1e-5)),
            ]),
            y_train[val_sub],
        )
        pred_stack = meta.predict_proba(
            np.column_stack([
                logit(np.clip(guide["test_pred"], 1e-5, 1 - 1e-5)),
                logit(np.clip(pred_pfn_rand, 1e-5, 1 - 1e-5)),
            ])
        )[:, 1]
    results["3. Stacking (LGBM + TabPFN)"] = (score_fn(y_test, pred_stack), t_lgb + t_pfn)

    # 4. Gain-Weighted Leaf Proximity Matrix
    t0 = time.time()
    leaf_prox = compute_weighted_leaf_proximity(
        guide["test_leaves"], guide["train_leaves"], guide["tree_weights"]
    )
    t_prox = time.time() - t0

    # 5. Ours-H1 (v2): Gain-Entropy Pruned + Gain-Weighted Leaf-Context ONLY (zero output blending!)
    t0 = time.time()
    pred_h1 = batched_local_tabpfn(
        X_train,
        y_train,
        X_test,
        leaf_prox,
        device=device,
        task=task,
        context_size=context_size,
        n_batches=10,
        feature_mask=feat_mask,
    )
    t_h1 = t_prox + (time.time() - t0)
    results["4. Ours-H1 v2 (Gain-Leaf Ctx ONLY)"] = (score_fn(y_test, pred_h1), t_h1)

    # 6. Ours-H2 (v2): Function-Space Gradient Step ONLY (Random Ctx + Gain-Entropy Pruned)
    t0 = time.time()
    neg_grad = y_train - guide["oof"]  # -dL/dF for both MSE and binary LogLoss!
    pfn_fg_rand = make_tabpfn_reg(device)
    pfn_fg_rand.fit(X_train[rand_ctx][:, feat_mask], neg_grad[rand_ctx])
    dg_rand = pfn_fg_rand.predict(X_test[:, feat_mask])
    if task == "regression":
        pred_h2 = guide["test_pred"] + dg_rand
    else:
        p0 = np.clip(guide["test_pred"], 1e-5, 1 - 1e-5)
        F0 = logit(p0)
        hess = p0 * (1.0 - p0)
        # Damped functional Newton step in logit space (zero clipping!)
        F1 = F0 + dg_rand / (hess + 0.05)
        pred_h2 = expit(F1)
    t_h2 = time.time() - t0
    results["5. Ours-H2 v2 (Func-Grad, Rand Ctx)"] = (score_fn(y_test, pred_h2), t_h2)

    # 7. Ours-Full (v2): Function-Space Preconditioned TFM (Gain-Entropy + Gain-Leaf Ctx + Func-Newton Step)
    t0 = time.time()
    dg_local = batched_local_tabpfn(
        X_train,
        neg_grad,
        X_test,
        leaf_prox,
        device=device,
        task="regression",
        context_size=context_size,
        n_batches=10,
        feature_mask=feat_mask,
    )
    if task == "regression":
        pred_full = guide["test_pred"] + dg_local
    else:
        p0 = np.clip(guide["test_pred"], 1e-5, 1 - 1e-5)
        F0 = logit(p0)
        hess = p0 * (1.0 - p0)
        F1 = F0 + dg_local / (hess + 0.05)
        pred_full = expit(F1)
    t_full = t_prox + (time.time() - t0)
    results["6. Ours-Full v2 (Func-Space TFM)"] = (score_fn(y_test, pred_full), t_full)

    # Print Main Comparison Table
    print(f"\n{'Method':<40} | {'Metrics':<32} | {'Time (s)':>8}")
    print("-" * 86)
    for m_name, (m_scores, m_time) in results.items():
        s_str = ", ".join(f"{k}={v:.4f}" for k, v in m_scores.items())
        print(f"{m_name:<40} | {s_str:<32} | {m_time:8.2f}")

    # 8. H3: Information-Theoretic Selective Deferral Curves
    # Normalized row weights from leaf proximity
    prox_norm = leaf_prox / np.maximum(leaf_prox.sum(axis=1, keepdims=True), 1e-8)
    rand_order = rng.permutation(len(X_test))

    if task == "regression":
        # Score A: Local conditional residual entropy (variance of OOF residuals in x's leaves)
        leaf_res_var = prox_norm @ (neg_grad**2)
        # Score B: Local reducible residual signal (|mean OOF residual in x's leaves|)
        leaf_bias_mag = np.abs(prox_norm @ neg_grad)
        ord_var = np.argsort(-leaf_res_var)
        ord_bias = np.argsort(-leaf_bias_mag)

        print(f"\n--- H3 (Reg): Deferral Curves (Leaf-Var Entropy vs Leaf-Bias Signal vs Random) ---")
        for frac in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
            k = int(round(frac * len(X_test)))
            p_var = guide["test_pred"].copy()
            p_bias = guide["test_pred"].copy()
            p_rnd = guide["test_pred"].copy()
            if k > 0:
                p_var[ord_var[:k]] = pred_full[ord_var[:k]]
                p_bias[ord_bias[:k]] = pred_full[ord_bias[:k]]
                p_rnd[rand_order[:k]] = pred_full[rand_order[:k]]
            print(
                f"  Defer {int(frac*100):3d}% | Leaf-Var: {score_fn(y_test, p_var)['RMSE']:.4f} "
                f"| Leaf-Bias: {score_fn(y_test, p_bias)['RMSE']:.4f} "
                f"| Random: {score_fn(y_test, p_rnd)['RMSE']:.4f}"
            )
    else:
        p0 = np.clip(guide["test_pred"], 1e-6, 1 - 1e-6)
        shannon_ent = -(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
        ord_ent = np.argsort(-shannon_ent)
        print(f"\n--- H3 (Clf): Deferral Curves (Shannon Entropy vs Random) ---")
        for frac in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
            k = int(round(frac * len(X_test)))
            p_ent = guide["test_pred"].copy()
            p_rnd = guide["test_pred"].copy()
            if k > 0:
                p_ent[ord_ent[:k]] = pred_full[ord_ent[:k]]
                p_rnd[rand_order[:k]] = pred_full[rand_order[:k]]
            s_ent = ", ".join(f"{mk}={mv:.4f}" for mk, mv in score_fn(y_test, p_ent).items())
            s_rnd = ", ".join(f"{mk}={mv:.4f}" for mk, mv in score_fn(y_test, p_rnd).items())
            print(f"  Defer {int(frac*100):3d}% | Shannon-Ent: {s_ent:<26} | Random: {s_rnd}")


def main():
    device = get_device()
    print(f"Running Smoke Test v2 (Function-Space + Information-Theoretic) on device={device}")

    # Dataset 1: California Housing
    cal = fetch_california_housing()
    run_benchmark(
        "California Housing (Real Reg)",
        cal.data,
        cal.target,
        task="regression",
        n_train_max=16000,
        n_test=400,
        context_size=800,
        device=device,
    )

    # Dataset 2: High-d Noisy Friedman + Thresholds (d=60: 5 signal + 55 noise)
    X_sig, y_sig = make_friedman1(n_samples=10400, n_features=10, noise=0.5, random_state=42)
    rng = np.random.default_rng(42)
    y_sig = y_sig + 4.0 * (X_sig[:, 0] > 0.5) * (X_sig[:, 1] < 0.6)
    X_noise = rng.normal(0, 1, size=(10400, 50))
    X_noisy = np.hstack([X_sig, X_noise])
    run_benchmark(
        "Noisy Friedman+Step (High-d Reg)",
        X_noisy,
        y_sig,
        task="regression",
        n_train_max=10000,
        n_test=400,
        context_size=800,
        device=device,
    )

    # Dataset 3: CoverType 1v2 (Real High-d Clf, d=54)
    cov = fetch_covtype()
    mask = np.isin(cov.target, [1, 2])
    X_cov = cov.data[mask]
    y_cov = (cov.target[mask] == 2).astype(int)
    sub_idx = rng.choice(len(X_cov), size=20000, replace=False)
    run_benchmark(
        "CoverType 1v2 (Real High-d Clf)",
        X_cov[sub_idx],
        y_cov[sub_idx],
        task="classification",
        n_train_max=15000,
        n_test=400,
        context_size=800,
        device=device,
    )


if __name__ == "__main__":
    main()
