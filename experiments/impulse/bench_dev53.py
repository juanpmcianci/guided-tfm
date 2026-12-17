"""Benchmark Impulse commercial-license models on the 53 real-labeled dev tables.

Strictly uses the pre-registered dev split in ``data/real_labeled/split.json`` (the 27 locked
clusters are NEVER touched here), with the exact same 75/25 outer split (seed=0, max_rows=3000)
as ``g1_dev_clean.csv`` so every model is directly comparable to TabICLv2.

Compares:
  1. Kumo_frozen      (NVIDIA Kumo-Tabular large, OpenMDW-1.1, num_estimators=4)
  2. Kumo_TTFT        (Kumo-Tabular + Per-Dataset Test-Time Fine-Tuning, exact step-0 fallback)
  3. LightPFN2        (LightPFN-2, Apache-2.0)
  4. LightGBM         (Tuned LightGBM, MIT)
  5. Impulse_Ens      (Inner-val-weighted ensemble of Kumo_TTFT + LightPFN2 + LightGBM)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from impulse.backbones import KumoTabularModel, LightPFNModel, TunedLightGBMModel
from impulse.ttft import KumoTTFTModel

DATA = Path("data/real_labeled")


def _load(did: int, max_rows: int, seed: int):
    d = pickle.load(open(DATA / f"did_{did}.pkl", "rb"))
    X, y, task = d["X"].reset_index(drop=True), np.asarray(d["y"]), d["task"]
    if task != "regression":
        vals, counts = np.unique(y, return_counts=True)
        keep = np.isin(y, vals[counts >= 10])
        X, y = X[keep].reset_index(drop=True), y[keep]
        y = np.unique(y, return_inverse=True)[1]
        if len(np.unique(y)) < 2:
            return None
        task = "binary" if len(np.unique(y)) == 2 else "multiclass"
    else:
        ok = np.isfinite(y)
        X, y = X[ok].reset_index(drop=True), y[ok].astype(float)
    if len(X) > max_rows:
        strat = y if task != "regression" else None
        idx, _ = train_test_split(np.arange(len(X)), train_size=max_rows, stratify=strat, random_state=seed)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    return X, y, task


def _pad_proba(p: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.full((len(p), n_classes), 1e-7, dtype=np.float64)
    for j, c in enumerate(classes):
        if 0 <= int(c) < n_classes:
            out[:, int(c)] = p[:, j]
    out = np.clip(out, 1e-7, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def run_table(did: int, max_rows: int, num_est: int, device: str, seed: int) -> list[dict]:
    loaded = _load(did, max_rows, seed)
    if loaded is None:
        return []
    X, y, task = loaded
    n_classes = int(len(np.unique(y))) if task != "regression" else 1
    strat = y if task != "regression" else None
    tr, te = train_test_split(np.arange(len(X)), test_size=0.25, stratify=strat, random_state=seed)
    X_tr, X_te, y_tr, y_te = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True), y[tr], y[te]

    # Inner 80/20 split inside X_tr strictly for learning ensemble weights (zero test leakage)
    strat_in = y_tr if (task != "regression" and np.bincount(y_tr).min() >= 2) else None
    tr_i, va_i = train_test_split(np.arange(len(X_tr)), test_size=0.2, stratify=strat_in, random_state=seed + 10)
    X_ti, X_vi, y_ti, y_vi = X_tr.iloc[tr_i].reset_index(drop=True), X_tr.iloc[va_i].reset_index(drop=True), y_tr[tr_i], y_tr[va_i]

    def eval_pred(p: np.ndarray) -> tuple[float, float]:
        if task == "regression":
            return float(root_mean_squared_error(y_te, p)), float("nan")
        ll = float(log_loss(y_te, np.clip(p, 1e-7, 1.0), labels=list(range(n_classes))))
        auc_err = float(1.0 - roc_auc_score(y_te, p[:, 1])) if task == "binary" else float("nan")
        return ll, auc_err

    # Fit inner models for ensemble weight selection
    va_preds = []
    for cls, kw in [
        (KumoTabularModel, dict(task=task, num_estimators=2, device=device, seed=seed)),
        (LightPFNModel, dict(task=task, device=device, seed=seed)),
        (TunedLightGBMModel, dict(task=task, seed=seed)),
    ]:
        mi = cls(**kw).fit(X_ti, y_ti)
        pv = mi.predict(X_vi) if task == "regression" else _pad_proba(mi.predict_proba(X_vi), mi.classes_, n_classes)
        va_preds.append(pv)

    # Fit full-train models and predict on test
    models = [
        ("Kumo_frozen", KumoTabularModel(task=task, num_estimators=num_est, device=device, seed=seed)),
        ("Kumo_TTFT", KumoTTFTModel(task=task, num_estimators=num_est, n_steps=16, device=device, seed=seed)),
        ("LightPFN2", LightPFNModel(task=task, device=device, seed=seed)),
        ("LightGBM", TunedLightGBMModel(task=task, seed=seed)),
    ]

    rows = []
    test_preds: dict[str, np.ndarray] = {}
    for name, m in models:
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        p = m.predict(X_te) if task == "regression" else _pad_proba(m.predict_proba(X_te), m.classes_, n_classes)
        dt = time.perf_counter() - t0
        loss, auc_err = eval_pred(p)
        test_preds[name] = p
        rows.append(
            dict(
                did=did,
                task=task,
                n_train=len(X_tr),
                n_cols=X.shape[1],
                n_classes=n_classes,
                method=name,
                loss=loss,
                auc_err=auc_err,
                time_s=round(dt, 2),
                ttft_step=int(getattr(m, "best_step_", 0)),
            )
        )

    # Optimize convex ensemble weights strictly on inner validation (with shrinkage toward Kumo)
    e0 = np.array([1.0, 0.0, 0.0])
    if task == "regression":
        V = np.column_stack(va_preds)
        var_y = max(float(np.var(y_vi)), 1e-8)
        res = minimize(
            lambda w: float(np.mean((y_vi - V @ w) ** 2)) + 0.003 * var_y * float(np.sum((w - e0) ** 2)),
            np.array([0.8, 0.1, 0.1]),
            bounds=[(0.0, 1.0)] * 3,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        w = res.x if res.success else e0
        if root_mean_squared_error(y_vi, V @ w) >= root_mean_squared_error(y_vi, va_preds[0]) * 0.995:
            w = e0
        p_ens = w[0] * test_preds["Kumo_TTFT"] + w[1] * test_preds["LightPFN2"] + w[2] * test_preds["LightGBM"]
    else:
        labels = list(range(n_classes))
        def _val_ll(w: np.ndarray) -> float:
            p = w[0] * va_preds[0] + w[1] * va_preds[1] + w[2] * va_preds[2]
            p = np.clip(p, 1e-7, 1.0)
            p /= p.sum(axis=1, keepdims=True)
            return float(log_loss(y_vi, p, labels=labels)) + 0.003 * float(np.sum((w - e0) ** 2))

        res = minimize(
            _val_ll,
            np.array([0.8, 0.1, 0.1]),
            bounds=[(0.0, 1.0)] * 3,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        w = res.x if res.success else e0
        base_ll = float(log_loss(y_vi, np.clip(va_preds[0], 1e-7, 1.0), labels=labels))
        ens_p_v = w[0] * va_preds[0] + w[1] * va_preds[1] + w[2] * va_preds[2]
        if float(log_loss(y_vi, np.clip(ens_p_v, 1e-7, 1.0), labels=labels)) >= base_ll * 0.995:
            w = e0
        p_ens = w[0] * test_preds["Kumo_TTFT"] + w[1] * test_preds["LightPFN2"] + w[2] * test_preds["LightGBM"]
        p_ens = np.clip(p_ens, 1e-7, 1.0)
        p_ens /= p_ens.sum(axis=1, keepdims=True)

    loss_e, auc_e = eval_pred(p_ens)
    rows.append(
        dict(
            did=did,
            task=task,
            n_train=len(X_tr),
            n_cols=X.shape[1],
            n_classes=n_classes,
            method="Impulse_Ens",
            loss=loss_e,
            auc_err=auc_e,
            time_s=0.0,
            ttft_step=0,
        )
    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=3000)
    ap.add_argument("--num-est", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/impulse/dev53_kumo_ttft.csv")
    args = ap.parse_args()

    split = json.loads((DATA / "split.json").read_text())
    dev_dids = [dids[0] for dids in split["dev"].values()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out)["did"]) if out.exists() else set()
    print(f"Impulse Dev53: {len(dev_dids)} dev tables | already done: {len(done)}", flush=True)

    for i, did in enumerate(dev_dids):
        if did in done:
            continue
        t0 = time.perf_counter()
        try:
            rows = run_table(did, args.max_rows, args.num_est, args.device, args.seed)
            if rows:
                pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
                r_map = {r["method"]: r["loss"] for r in rows}
                step = next(r["ttft_step"] for r in rows if r["method"] == "Kumo_TTFT")
                print(
                    f"[{i+1:2d}/{len(dev_dids)}] did={did:5d} ({rows[0]['task'][:3]}) | "
                    f"Kumo={r_map['Kumo_frozen']:.4f} TTFT={r_map['Kumo_TTFT']:.4f}(s={step:2d}) "
                    f"LPFN={r_map['LightPFN2']:.4f} LGB={r_map['LightGBM']:.4f} Ens={r_map['Impulse_Ens']:.4f} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
        except Exception as e:
            print(f"[{i+1:2d}/{len(dev_dids)}] did={did} FAILED {type(e).__name__}: {str(e)[:140]}", flush=True)


if __name__ == "__main__":
    main()
